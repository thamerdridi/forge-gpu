//! Translates the optimized Yul of one test into CUDA C++.

use crate::yul::{
    Block, Case, CaseValue, Expression, FunctionDefinition, Literal, Object, Statement,
};
use alloy_primitives::{Selector, U256};
use eyre::{Result, bail};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
    str::FromStr,
};

const PRELUDE: &str = include_str!("../runtime/evm.cuh");
const HALT_CHECK: &str = "if (ctx.halted) return;\n";

/// A Yul builtin with its argument and return counts. A context builtin reads or changes the
/// case context and can halt the case. Every other builtin is pure and returns one word.
struct Builtin {
    name: &'static str,
    arguments: usize,
    returns: usize,
    context: bool,
}

const fn pure(name: &'static str, arguments: usize) -> Builtin {
    Builtin {
        name,
        arguments,
        returns: 1,
        context: false,
    }
}

const fn context(name: &'static str, arguments: usize, returns: usize) -> Builtin {
    Builtin {
        name,
        arguments,
        returns,
        context: true,
    }
}

const BUILTINS: &[Builtin] = &[
    pure("add", 2),
    pure("sub", 2),
    pure("mul", 2),
    pure("div", 2),
    pure("sdiv", 2),
    pure("mod", 2),
    pure("smod", 2),
    pure("addmod", 3),
    pure("mulmod", 3),
    pure("exp", 2),
    pure("signextend", 2),
    pure("lt", 2),
    pure("gt", 2),
    pure("slt", 2),
    pure("sgt", 2),
    pure("eq", 2),
    pure("iszero", 1),
    pure("and", 2),
    pure("or", 2),
    pure("xor", 2),
    pure("not", 1),
    pure("byte", 2),
    pure("shl", 2),
    pure("shr", 2),
    pure("sar", 2),
    pure("memoryguard", 1),
    context("calldataload", 1, 1),
    context("calldatasize", 0, 1),
    context("callvalue", 0, 1),
    context("mload", 1, 1),
    context("mstore", 2, 0),
    context("mstore8", 2, 0),
    context("mcopy", 3, 0),
    context("calldatacopy", 3, 0),
    context("keccak256", 2, 1),
    context("return", 2, 0),
    context("revert", 2, 0),
    context("stop", 0, 0),
    context("sload", 1, 1),
    context("sstore", 2, 0),
    context("address", 0, 1),
    context("caller", 0, 1),
    context("origin", 0, 1),
    context("timestamp", 0, 1),
    context("number", 0, 1),
    context("chainid", 0, 1),
    context("basefee", 0, 1),
    context("coinbase", 0, 1),
    context("gaslimit", 0, 1),
    context("prevrandao", 0, 1),
    context("gasprice", 0, 1),
    context("balance", 1, 1),
    context("selfbalance", 0, 1),
    context("extcodesize", 1, 1),
    context("extcodehash", 1, 1),
];

pub fn translate(deployed: &Object, selector: Selector) -> Result<String> {
    let mut functions = BTreeMap::new();
    collect_functions(&deployed.code.block, &mut functions)?;
    let mut translator = Translator {
        selector: U256::from_be_slice(selector.as_slice()),
        functions,
        queued: BTreeSet::new(),
        pending: Vec::new(),
        temporaries: 0,
        labels: 0,
        loops: Vec::new(),
    };
    let mut body = String::new();
    translator.block(&deployed.code.block, &mut body)?;
    let mut declarations = String::new();
    let mut definitions = String::new();
    while let Some(name) = translator.pending.pop() {
        translator.function(name, &mut declarations, &mut definitions)?;
    }
    Ok(format!(
        "{PRELUDE}\n{declarations}\n{definitions}\n__device__ void forge_gpu_test(Context& ctx)\n{body}"
    ))
}

fn collect_functions<'a>(
    block: &'a Block,
    functions: &mut BTreeMap<&'a str, &'a FunctionDefinition>,
) -> Result<()> {
    for statement in &block.statements {
        match statement {
            Statement::YulFunctionDefinition(function) => {
                if functions.insert(&function.name, function).is_some() {
                    bail!("duplicate Yul function {}", function.name);
                }
                collect_functions(&function.body, functions)?;
            }
            Statement::YulBlock(block) | Statement::YulIf { body: block, .. } => {
                collect_functions(block, functions)?
            }
            Statement::YulForLoop {
                pre, post, body, ..
            } => {
                for block in [pre, post, body] {
                    collect_functions(block, functions)?;
                }
            }
            Statement::YulSwitch { cases, .. } => {
                for case in cases {
                    collect_functions(&case.body, functions)?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

struct Translator<'a> {
    selector: U256,
    functions: BTreeMap<&'a str, &'a FunctionDefinition>,
    queued: BTreeSet<&'a str>,
    pending: Vec<&'a str>,
    temporaries: usize,
    labels: usize,
    loops: Vec<usize>,
}

impl<'a> Translator<'a> {
    fn function(
        &mut self,
        name: &'a str,
        declarations: &mut String,
        definitions: &mut String,
    ) -> Result<()> {
        let function = self.functions[name];
        let parameters = std::iter::once("Context& ctx".to_string())
            .chain(
                function
                    .parameters
                    .iter()
                    .map(|parameter| format!("Word {}", variable(&parameter.name))),
            )
            .chain(
                function
                    .return_variables
                    .iter()
                    .map(|output| format!("Word& {}", variable(&output.name))),
            )
            .collect::<Vec<_>>()
            .join(", ");
        let signature = format!("__device__ void {}({parameters})", function_name(name));
        writeln!(declarations, "{signature};")?;
        writeln!(definitions, "{signature} {{")?;
        for output in &function.return_variables {
            writeln!(definitions, "{} = word_zero();", variable(&output.name))?;
        }
        self.block(&function.body, definitions)?;
        definitions.push_str("}\n");
        Ok(())
    }

    fn block(&mut self, block: &'a Block, out: &mut String) -> Result<()> {
        out.push_str("{\n");
        for statement in &block.statements {
            self.statement(statement, out)?;
        }
        out.push_str("}\n");
        Ok(())
    }

    fn statement(&mut self, statement: &'a Statement, out: &mut String) -> Result<()> {
        match statement {
            Statement::YulBlock(block) => self.block(block, out)?,
            Statement::YulFunctionDefinition(_) => {}
            Statement::YulVariableDeclaration { variables, value } => {
                let names: Vec<_> = variables
                    .iter()
                    .map(|typed| variable(&typed.name))
                    .collect();
                match value {
                    Some(value @ Expression::YulFunctionCall { .. }) if names.len() > 1 => {
                        for name in &names {
                            writeln!(out, "Word {name};")?;
                        }
                        self.call(value, &names, out)?;
                    }
                    Some(value) => {
                        let value = self.expression(value, out)?;
                        writeln!(out, "Word {} = {value};", names[0])?;
                    }
                    None => {
                        for name in &names {
                            writeln!(out, "Word {name} = word_zero();")?;
                        }
                    }
                }
            }
            Statement::YulAssignment {
                variable_names,
                value,
            } => {
                let names: Vec<_> = variable_names
                    .iter()
                    .map(|identifier| variable(&identifier.name))
                    .collect();
                if names.len() > 1 {
                    self.call(value, &names, out)?;
                } else {
                    let value = self.expression(value, out)?;
                    writeln!(out, "{} = {value};", names[0])?;
                }
            }
            Statement::YulExpressionStatement { expression } => self.call(expression, &[], out)?,
            Statement::YulIf { condition, body } => {
                let condition = self.expression(condition, out)?;
                writeln!(out, "if (!is_zero({condition}))")?;
                self.block(body, out)?;
            }
            Statement::YulSwitch { expression, cases } => self.switch(expression, cases, out)?,
            Statement::YulLeave => out.push_str("return;\n"),
            Statement::YulForLoop {
                pre,
                condition,
                post,
                body,
            } => {
                self.labels += 1;
                let label = self.labels;
                // Variables declared in `pre` stay visible in the condition, body and `post`.
                out.push_str("{\n");
                for statement in &pre.statements {
                    self.statement(statement, out)?;
                }
                out.push_str("for (;;) {\n");
                let condition = self.expression(condition, out)?;
                writeln!(out, "if (is_zero({condition})) break;")?;
                self.loops.push(label);
                self.block(body, out)?;
                self.loops.pop();
                writeln!(out, "continue_{label}:;")?;
                self.block(post, out)?;
                out.push_str("}\n}\n");
            }
            Statement::YulBreak => out.push_str("break;\n"),
            Statement::YulContinue => {
                writeln!(out, "goto continue_{};", self.loops.last().unwrap())?;
            }
        }
        Ok(())
    }

    /// A switch on the selector keeps only the test case. Every other selector stops the case
    /// and sends it to CPU replay.
    fn switch(
        &mut self,
        expression: &'a Expression,
        cases: &'a [Case],
        out: &mut String,
    ) -> Result<()> {
        let dispatcher = is_dispatcher(expression);
        let value = self.expression(expression, out)?;
        let mut default = None;
        for case in cases {
            match &case.value {
                CaseValue::Default(_) => default = Some(&case.body),
                CaseValue::Literal(literal) => {
                    if dispatcher && number(literal)? != self.selector {
                        continue;
                    }
                    writeln!(out, "if (is_equal({value}, {}))", word(literal)?)?;
                    self.block(&case.body, out)?;
                    out.push_str("else ");
                }
            }
        }
        if dispatcher {
            out.push_str("{ evm_unsupported(ctx); return; }\n");
        } else if let Some(body) = default {
            self.block(body, out)?;
        } else {
            out.push_str("{}\n");
        }
        Ok(())
    }

    fn expression(&mut self, expression: &'a Expression, out: &mut String) -> Result<String> {
        match expression {
            Expression::YulIdentifier(identifier) => Ok(variable(&identifier.name)),
            Expression::YulLiteral(literal) => word(literal),
            Expression::YulFunctionCall { .. } => {
                self.temporaries += 1;
                let temporary = format!("t_{}", self.temporaries);
                writeln!(out, "Word {temporary};")?;
                self.call(expression, std::slice::from_ref(&temporary), out)?;
                Ok(temporary)
            }
        }
    }

    fn call(
        &mut self,
        expression: &'a Expression,
        outputs: &[String],
        out: &mut String,
    ) -> Result<()> {
        let Expression::YulFunctionCall {
            function_name: name,
            arguments,
        } = expression
        else {
            bail!("expected a Yul function call");
        };
        let name = name.name.as_str();
        // Yul evaluates arguments from right to left.
        let mut values = Vec::new();
        for argument in arguments.iter().rev() {
            values.push(self.expression(argument, out)?);
        }
        values.reverse();
        if let Some(builtin) = BUILTINS.iter().find(|builtin| builtin.name == name) {
            if values.len() != builtin.arguments || outputs.len() != builtin.returns {
                bail!("invalid arity for Yul builtin {name}");
            }
            if builtin.context {
                let arguments = std::iter::once("ctx".to_string())
                    .chain(values)
                    .chain(outputs.iter().cloned());
                writeln!(
                    out,
                    "evm_{name}({});",
                    arguments.collect::<Vec<_>>().join(", ")
                )?;
                out.push_str(HALT_CHECK);
            } else {
                writeln!(out, "{} = evm_{name}({});", outputs[0], values.join(", "))?;
            }
        } else if let Some(function) = self.functions.get(name) {
            if values.len() != function.parameters.len()
                || outputs.len() != function.return_variables.len()
            {
                bail!("invalid arity for Yul function {name}");
            }
            if self.queued.insert(name) {
                self.pending.push(name);
            }
            let arguments = std::iter::once("ctx".to_string())
                .chain(values)
                .chain(outputs.iter().cloned());
            writeln!(
                out,
                "{}({});",
                function_name(name),
                arguments.collect::<Vec<_>>().join(", ")
            )?;
            out.push_str(HALT_CHECK);
        } else {
            bail!("unsupported Yul builtin {name}");
        }
        Ok(())
    }
}

/// Matches `shr(224, calldataload(0))`.
fn is_dispatcher(expression: &Expression) -> bool {
    let Expression::YulFunctionCall {
        function_name,
        arguments,
    } = expression
    else {
        return false;
    };
    let [
        Expression::YulLiteral(shift),
        Expression::YulFunctionCall {
            function_name: load,
            arguments: offset,
        },
    ] = arguments.as_slice()
    else {
        return false;
    };
    function_name.name == "shr"
        && number(shift).is_ok_and(|shift| shift == U256::from(224))
        && load.name == "calldataload"
        && matches!(offset.as_slice(), [Expression::YulLiteral(zero)] if number(zero).is_ok_and(|zero| zero.is_zero()))
}

fn number(literal: &Literal) -> Result<U256> {
    match literal.kind.as_str() {
        "number" => Ok(U256::from_str(&literal.value)?),
        "bool" => Ok(U256::from(literal.value == "true")),
        kind => bail!("unsupported Yul literal kind {kind}"),
    }
}

fn word(literal: &Literal) -> Result<String> {
    let limbs: Vec<_> = number(literal)?
        .as_limbs()
        .iter()
        .flat_map(|limb| [*limb as u32, (*limb >> 32) as u32])
        .map(|limb| format!("{limb:#x}u"))
        .collect();
    Ok(format!("word({})", limbs.join(", ")))
}

/// Escapes a Yul identifier into a unique C++ identifier.
fn escape(name: &str) -> String {
    name.replace('_', "__")
        .replace('.', "_d")
        .replace('$', "_s")
}

fn variable(name: &str) -> String {
    format!("v_{}", escape(name))
}

fn function_name(name: &str) -> String {
    format!("f_{}", escape(name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        gpu::{Module, STATUS_RETURN, STATUS_REVERT},
        reference::Project,
    };
    use alloy_dyn_abi::{DynSolValue, JsonAbiExt};
    use alloy_primitives::{Bytes, bytes, keccak256};
    use std::path::Path;

    #[tokio::test(flavor = "multi_thread")]
    async fn gpu_verdicts_match_forge() {
        let project = Project::load(Path::new("fixtures/arithmetic"))
            .await
            .unwrap();
        let deployed = project.deployed_yul("ArithmeticTest").unwrap();
        let source = translate(&deployed, Selector::from([0x6b, 0x60, 0xa8, 0x58])).unwrap();
        let module = Module::compile(&source).unwrap();
        let fixture = project.setup("ArithmeticTest").unwrap();
        let calldata: [Bytes; 6] = [
            // testFuzz_CheckedAdd(1, 2)
            bytes!("6b60a858" "0000000000000000000000000000000000000000000000000000000000000001" "0000000000000000000000000000000000000000000000000000000000000002"),
            // testFuzz_CheckedAdd(2^128 - 1, 1) takes the overflow path.
            bytes!("6b60a858" "00000000000000000000000000000000ffffffffffffffffffffffffffffffff" "0000000000000000000000000000000000000000000000000000000000000001"),
            // testFuzz_CheckedAdd(2^128 - 1, 0) is the largest sum without overflow.
            bytes!("6b60a858" "00000000000000000000000000000000ffffffffffffffffffffffffffffffff" "0000000000000000000000000000000000000000000000000000000000000000"),
            // The first argument does not fit in uint128.
            bytes!("6b60a858" "0000000000000000000000000000000100000000000000000000000000000000" "0000000000000000000000000000000000000000000000000000000000000001"),
            // The second argument is missing.
            bytes!("6b60a858" "0000000000000000000000000000000000000000000000000000000000000001"),
            // Shorter than a selector.
            bytes!("6b60a8"),
        ];
        let results = module.run(&fixture.snapshot().world(), &calldata).unwrap();
        for (case, result) in calldata.into_iter().zip(results) {
            let expected = project.replay(&fixture, case).unwrap();
            assert_eq!(
                result.verdict(&project.runner.revert_decoder),
                Some(expected)
            );
        }
        // Any other selector goes to CPU replay.
        let other = bytes!("40bcb0ea" "0000000000000000000000000000000000000000000000000000000000000001" "0000000000000000000000000000000000000000000000000000000000000002");
        let results = module.run(&fixture.snapshot().world(), &[other]).unwrap();
        assert_eq!(results[0].verdict(&project.runner.revert_decoder), None);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn outputs_match_the_evm() {
        let project = Project::load(Path::new("fixtures/arithmetic"))
            .await
            .unwrap();
        let deployed = project.deployed_yul("OpcodesTest").unwrap();
        let fixture = project.setup("OpcodesTest").unwrap();
        let values = [
            U256::ZERO,
            U256::from(1),
            U256::from(2),
            U256::from(30),
            U256::from(31),
            U256::from(32),
            U256::from(255),
            U256::from(256),
            U256::from(1) << 128,
            U256::MAX >> 1,
            U256::from(1) << 255,
            U256::MAX - U256::from(1),
            U256::MAX,
            U256::from_str("0xdeadbeef0123456789abcdef0fedcba98765432100112233445566778899aabb")
                .unwrap(),
        ];
        for signature in [
            "testFuzz_Arithmetic(uint256,uint256,uint256)",
            "testFuzz_Bitwise(uint256,uint256,uint256)",
            "testFuzz_Loop(uint256,uint256,uint256)",
            "testFuzz_Memory(uint256,uint256,uint256)",
        ] {
            let selector = Selector::from_slice(&keccak256(signature)[..4]);
            let module = Module::compile(&translate(&deployed, selector).unwrap()).unwrap();
            let mut calldata = Vec::new();
            for first in values {
                for second in values {
                    for third in values {
                        let words = [first, second, third].map(|value| value.to_be_bytes::<32>());
                        calldata.push(Bytes::from([selector.as_slice(), &words.concat()].concat()));
                    }
                }
            }
            let results = module.run(&fixture.snapshot().world(), &calldata).unwrap();
            for (case, result) in calldata.into_iter().zip(results) {
                let expected = project.call(&fixture, case).unwrap();
                assert!(!expected.reverted);
                assert_eq!(
                    (result.status, result.output()),
                    (STATUS_RETURN, expected.result.as_ref())
                );
            }
        }
    }

    /// Valid encodings, encodings with one corrupted word, truncated and extended calldata.
    #[tokio::test(flavor = "multi_thread")]
    async fn dynamic_inputs_match_the_evm() {
        let project = Project::load(Path::new("fixtures/arithmetic"))
            .await
            .unwrap();
        let (_, contract) = project.test_contract("DynamicTest").unwrap();
        let function = &contract.abi.function("testFuzz_Dynamic").unwrap()[0];
        let deployed = project.deployed_yul("DynamicTest").unwrap();
        let module = Module::compile(&translate(&deployed, function.selector()).unwrap()).unwrap();
        let fixture = project.setup("DynamicTest").unwrap();
        let mut calldata = Vec::new();
        for data_length in [0u8, 1, 31, 32, 33, 64, 100] {
            for values_length in [0, 1, 2, 5, 20] {
                let data = DynSolValue::Bytes((0..data_length).collect());
                let values = (0..values_length)
                    .map(|index| DynSolValue::Uint(U256::MAX - U256::from(index), 256))
                    .collect();
                let valid = function
                    .abi_encode_input(&[data, DynSolValue::Array(values)])
                    .unwrap();
                for word in 0..(valid.len() - 4) / 32 {
                    for replacement in [
                        U256::ZERO,
                        U256::from(0x20),
                        U256::from(0x40),
                        U256::from(1) << 64,
                        U256::MAX,
                    ] {
                        let mut corrupted = valid.clone();
                        corrupted[4 + word * 32..][..32]
                            .copy_from_slice(&replacement.to_be_bytes::<32>());
                        calldata.push(Bytes::from(corrupted));
                    }
                }
                calldata.push(Bytes::from(valid[..valid.len() - 1].to_vec()));
                calldata.push(Bytes::from([valid.as_slice(), &[0xff]].concat()));
                calldata.push(Bytes::from(valid));
            }
        }
        let results = module.run(&fixture.snapshot().world(), &calldata).unwrap();
        let mut on_gpu = 0;
        for (case, result) in calldata.iter().zip(results) {
            if result.status != STATUS_RETURN && result.status != STATUS_REVERT {
                continue;
            }
            let expected = project.call(&fixture, case.clone()).unwrap();
            let status = if expected.reverted {
                STATUS_REVERT
            } else {
                STATUS_RETURN
            };
            assert_eq!(
                (result.status, result.output()),
                (status, expected.result.as_ref())
            );
            on_gpu += 1;
        }
        assert!(on_gpu * 2 > calldata.len());
    }

    /// Writes over a base set by setUp, explicit zero writes, writes beyond the overlay
    /// capacity and every environment builtin.
    #[tokio::test(flavor = "multi_thread")]
    async fn storage_matches_the_evm() {
        let project = Project::load(Path::new("fixtures/arithmetic"))
            .await
            .unwrap();
        let (_, contract) = project.test_contract("StorageTest").unwrap();
        let function = &contract.abi.function("testFuzz_Storage").unwrap()[0];
        let deployed = project.deployed_yul("StorageTest").unwrap();
        let module = Module::compile(&translate(&deployed, function.selector()).unwrap()).unwrap();
        let fixture = project.setup("StorageTest").unwrap();
        let alice_slot = keccak256(
            [
                U256::from(0xA11CE).to_be_bytes::<32>(),
                U256::from(1).to_be_bytes::<32>(),
            ]
            .concat(),
        );
        let mut calldata = Vec::new();
        for amount in [0u64, 1, 3, 1000, 1001, 1100, 1199] {
            for slot in [
                U256::ZERO,
                U256::from(1),
                alice_slot.into(),
                U256::from(0x1005),
                U256::MAX,
            ] {
                for writes in [0u64, 5, 28, 29, 30, 39] {
                    let arguments = [
                        DynSolValue::Uint(U256::from(amount), 256),
                        DynSolValue::Uint(slot, 256),
                        DynSolValue::Uint(U256::from(writes), 256),
                    ];
                    calldata.push(Bytes::from(function.abi_encode_input(&arguments).unwrap()));
                }
            }
        }
        let results = module.run(&fixture.snapshot().world(), &calldata).unwrap();
        let mut on_gpu = 0;
        for (case, result) in calldata.iter().zip(results) {
            if result.status != STATUS_RETURN && result.status != STATUS_REVERT {
                continue;
            }
            let expected = project.call(&fixture, case.clone()).unwrap();
            let status = if expected.reverted {
                STATUS_REVERT
            } else {
                STATUS_RETURN
            };
            assert_eq!(
                (result.status, result.output()),
                (status, expected.result.as_ref())
            );
            on_gpu += 1;
        }
        assert!(on_gpu * 2 > calldata.len());
    }
}
