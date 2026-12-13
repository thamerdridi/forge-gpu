//! Translates the optimized Yul of one test and of the contracts it calls into CUDA C++.

use crate::yul::{
    Block, Case, CaseValue, Expression, FunctionDefinition, Literal, Object, Statement,
};
use alloy_primitives::{Address, Selector, U256};
use eyre::{Result, bail};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
    str::FromStr,
};

const PRELUDE: &str = include_str!("../runtime/evm.cuh");
const HALT_CHECK: &str = "if (ctx.halted) return;\n";
const UNSUPPORTED: &str = "{ evm_unsupported(ctx); return; }\n";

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
    context("pop", 1, 0),
    context("invalid", 0, 0),
    context("log0", 2, 0),
    context("log1", 3, 0),
    context("log2", 4, 0),
    context("log3", 5, 0),
    context("log4", 6, 0),
    context("returndatasize", 0, 1),
    context("returndatacopy", 3, 0),
    // The translator drops the leading gas() argument of calls.
    context("call", 6, 1),
    context("staticcall", 5, 1),
];

/// A deployed contract of the post-setup state.
pub struct Contract {
    pub address: Address,
    pub object: Object,
    /// Immutable values read from the deployed code, by AST id.
    pub immutables: BTreeMap<String, U256>,
}

/// The test contract runs only the case of `selector`. Every other contract runs its full
/// dispatcher when a call reaches its address.
pub fn translate(contracts: &[Contract], test: Address, selector: Selector) -> Result<String> {
    if !contracts.iter().any(|contract| contract.address == test) {
        bail!("test contract not found in the post-setup state");
    }
    let mut declarations = String::new();
    let mut definitions = String::new();
    let mut entries = String::new();
    let mut dispatch = String::new();
    for (index, contract) in contracts.iter().enumerate() {
        let is_test = contract.address == test;
        let mut functions = BTreeMap::new();
        collect_functions(&contract.object.code.block, &mut functions)?;
        let mut translator = Translator {
            selector: is_test.then(|| U256::from_be_slice(selector.as_slice())),
            immutables: &contract.immutables,
            prefix: format!("f{index}"),
            functions,
            queued: BTreeSet::new(),
            pending: Vec::new(),
            temporaries: 0,
            labels: 0,
            loops: Vec::new(),
        };
        let mut body = String::new();
        translator.block(&contract.object.code.block, &mut body)?;
        while let Some(name) = translator.pending.pop() {
            translator.function(name, &mut declarations, &mut definitions)?;
        }
        if is_test {
            writeln!(
                entries,
                "__device__ void forge_gpu_test(Context& ctx)\n{body}"
            )?;
        } else {
            writeln!(
                entries,
                "__device__ void contract_{index}(Context& ctx)\n{body}"
            )?;
            let address = word_of(U256::from_be_slice(contract.address.as_slice()));
            writeln!(
                dispatch,
                "if (is_equal(ctx.address, {address})) {{ contract_{index}(ctx); return true; }}"
            )?;
        }
    }
    Ok(format!(
        "{PRELUDE}\n{declarations}\n{definitions}\n{entries}\n__device__ bool run_contract(Context& ctx) {{\n{dispatch}return false;\n}}\n"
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
    selector: Option<U256>,
    immutables: &'a BTreeMap<String, U256>,
    prefix: String,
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
        let signature = format!("__device__ void {}({parameters})", self.function_name(name));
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
                    if dispatcher
                        && self.selector.is_some()
                        && Some(number(literal)?) != self.selector
                    {
                        continue;
                    }
                    writeln!(out, "if (is_equal({value}, {}))", word(literal)?)?;
                    self.block(&case.body, out)?;
                    out.push_str("else ");
                }
            }
        }
        if dispatcher && self.selector.is_some() {
            out.push_str(UNSUPPORTED);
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
        if name == "loadimmutable" {
            let [Expression::YulLiteral(Literal { value: id, .. })] = arguments.as_slice() else {
                bail!("invalid loadimmutable");
            };
            let Some(value) = self.immutables.get(id) else {
                bail!("immutable {id} not found in the deployed code");
            };
            writeln!(out, "{} = {};", outputs[0], word_of(*value))?;
            return Ok(());
        }
        let arguments = match (name, arguments.split_first()) {
            ("call" | "staticcall", Some((first, rest))) if is_gas(first) => rest,
            ("call" | "staticcall", _) => {
                out.push_str(UNSUPPORTED);
                return Ok(());
            }
            _ => arguments.as_slice(),
        };
        let builtin = BUILTINS.iter().find(|builtin| builtin.name == name);
        if builtin.is_none() && !self.functions.contains_key(name) {
            out.push_str(UNSUPPORTED);
            return Ok(());
        }
        // Yul evaluates arguments from right to left.
        let mut values = Vec::new();
        for argument in arguments.iter().rev() {
            values.push(self.expression(argument, out)?);
        }
        values.reverse();
        if let Some(builtin) = builtin {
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
        } else {
            let function = self.functions[name];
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
                self.function_name(name),
                arguments.collect::<Vec<_>>().join(", ")
            )?;
            out.push_str(HALT_CHECK);
        }
        Ok(())
    }

    fn function_name(&self, name: &str) -> String {
        format!("{}_{}", self.prefix, escape(name))
    }
}

/// Matches `gas()`. Without gas metering the translator forwards all gas to every call.
fn is_gas(expression: &Expression) -> bool {
    matches!(expression, Expression::YulFunctionCall { function_name, arguments } if function_name.name == "gas" && arguments.is_empty())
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
        // A string literal is its bytes, left aligned in the word.
        "string" => {
            let bytes = match &literal.hex_value {
                Some(hex) => alloy_primitives::hex::decode(hex)?,
                None => literal.value.as_bytes().to_vec(),
            };
            if bytes.len() > 32 {
                bail!("Yul string literal longer than 32 bytes");
            }
            let mut word = [0u8; 32];
            word[..bytes.len()].copy_from_slice(&bytes);
            Ok(U256::from_be_bytes(word))
        }
        kind => bail!("unsupported Yul literal kind {kind}"),
    }
}

fn word(literal: &Literal) -> Result<String> {
    Ok(word_of(number(literal)?))
}

fn word_of(value: U256) -> String {
    let limbs: Vec<_> = value
        .as_limbs()
        .iter()
        .flat_map(|limb| [*limb as u32, (*limb >> 32) as u32])
        .map(|limb| format!("{limb:#x}u"))
        .collect();
    format!("word({})", limbs.join(", "))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        gpu::{Module, STATUS_RETURN, STATUS_REVERT},
        reference::Project,
    };
    use alloy_dyn_abi::{DynSolValue, JsonAbiExt};
    use alloy_primitives::{Bytes, bytes, keccak256};
    use foundry_evm::constants::CHEATCODE_ADDRESS;
    use std::path::Path;

    #[tokio::test(flavor = "multi_thread")]
    async fn gpu_verdicts_match_forge() {
        let project = Project::load(Path::new("fixtures/arithmetic"))
            .await
            .unwrap();
        let fixture = project.setup("ArithmeticTest").unwrap();
        let contracts = project.contracts(&fixture).unwrap();
        let selector = Selector::from([0x6b, 0x60, 0xa8, 0x58]);
        let source = translate(&contracts, fixture.address, selector).unwrap();
        let module = Module::compile(&source).unwrap();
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
        let results = module
            .run(&fixture.snapshot().world(), &calldata, true)
            .unwrap();
        for (case, result) in calldata.into_iter().zip(results) {
            let expected = project.replay(&fixture, case).unwrap();
            assert_eq!(
                result.verdict(&project.runner.revert_decoder),
                Some(expected)
            );
        }
        // testFuzz_AssumeNonZero(0, 1) is rejected through vm.assume on the device.
        let assume = Selector::from([0x40, 0xbc, 0xb0, 0xea]);
        let module =
            Module::compile(&translate(&contracts, fixture.address, assume).unwrap()).unwrap();
        let calldata: [Bytes; 3] = [
            bytes!("40bcb0ea" "0000000000000000000000000000000000000000000000000000000000000000" "0000000000000000000000000000000000000000000000000000000000000001"),
            bytes!("40bcb0ea" "0000000000000000000000000000000000000000000000000000000000000001" "0000000000000000000000000000000000000000000000000000000000000002"),
            bytes!("40bcb0ea" "00000000000000000000000000000000ffffffffffffffffffffffffffffffff" "0000000000000000000000000000000000000000000000000000000000000001"),
        ];
        let results = module
            .run(&fixture.snapshot().world(), &calldata, true)
            .unwrap();
        for (case, result) in calldata.into_iter().zip(results) {
            let expected = project.replay(&fixture, case).unwrap();
            assert_eq!(
                result.verdict(&project.runner.revert_decoder),
                Some(expected)
            );
        }
        // Any other selector goes to CPU replay.
        let other = bytes!("6b60a858" "0000000000000000000000000000000000000000000000000000000000000001" "0000000000000000000000000000000000000000000000000000000000000002");
        let results = module
            .run(&fixture.snapshot().world(), &[other], true)
            .unwrap();
        assert_eq!(results[0].verdict(&project.runner.revert_decoder), None);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn outputs_match_the_evm() {
        let project = Project::load(Path::new("fixtures/arithmetic"))
            .await
            .unwrap();
        let fixture = project.setup("OpcodesTest").unwrap();
        let contracts = project.contracts(&fixture).unwrap();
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
            let source = translate(&contracts, fixture.address, selector).unwrap();
            let module = Module::compile(&source).unwrap();
            let mut calldata = Vec::new();
            for first in values {
                for second in values {
                    for third in values {
                        let words = [first, second, third].map(|value| value.to_be_bytes::<32>());
                        calldata.push(Bytes::from([selector.as_slice(), &words.concat()].concat()));
                    }
                }
            }
            let results = module
                .run(&fixture.snapshot().world(), &calldata, true)
                .unwrap();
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
        let fixture = project.setup("DynamicTest").unwrap();
        let contracts = project.contracts(&fixture).unwrap();
        let source = translate(&contracts, fixture.address, function.selector()).unwrap();
        let module = Module::compile(&source).unwrap();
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
        let results = module
            .run(&fixture.snapshot().world(), &calldata, true)
            .unwrap();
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
        let fixture = project.setup("StorageTest").unwrap();
        let contracts = project.contracts(&fixture).unwrap();
        let source = translate(&contracts, fixture.address, function.selector()).unwrap();
        let module = Module::compile(&source).unwrap();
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
        let results = module
            .run(&fixture.snapshot().world(), &calldata, true)
            .unwrap();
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

    /// Calls through a test, a vault and a token, with reverts after token writes, rollback under
    /// try/catch, an immutable, logs and vm.assume.
    #[tokio::test(flavor = "multi_thread")]
    async fn calls_match_the_evm() {
        let project = Project::load(Path::new("fixtures/arithmetic"))
            .await
            .unwrap();
        let (_, contract) = project.test_contract("VaultTest").unwrap();
        let fixture = project.setup("VaultTest").unwrap();
        let contracts = project.contracts(&fixture).unwrap();
        assert_eq!(contracts.len(), 3);
        let amounts = [0u64, 1, 12, 13, 26, 500, 999, 1000, 1001]
            .map(U256::from)
            .into_iter()
            .chain([U256::MAX]);
        let receivers = [
            Address::ZERO,
            fixture.address,
            contracts[0].address,
            Address::repeat_byte(0xbe),
        ];
        let deposit = &contract.abi.function("testFuzz_Deposit").unwrap()[0];
        let try_deposit = &contract.abi.function("testFuzz_TryDeposit").unwrap()[0];
        let mut deposits = Vec::new();
        let mut try_deposits = Vec::new();
        for amount in amounts {
            for receiver in receivers {
                let arguments = [
                    DynSolValue::Uint(amount, 256),
                    DynSolValue::Address(receiver),
                ];
                deposits.push(Bytes::from(deposit.abi_encode_input(&arguments).unwrap()));
            }
            let arguments = [DynSolValue::Uint(amount, 256)];
            try_deposits.push(Bytes::from(
                try_deposit.abi_encode_input(&arguments).unwrap(),
            ));
        }
        let world = fixture.snapshot().world();
        for (function, calldata) in [(deposit, deposits), (try_deposit, try_deposits)] {
            let source = translate(&contracts, fixture.address, function.selector()).unwrap();
            let module = Module::compile(&source).unwrap();
            let results = module.run(&world, &calldata, true).unwrap();
            let compact = module.run(&world, &calldata, false).unwrap();
            for ((case, result), compact) in calldata.into_iter().zip(results).zip(compact) {
                let decoder = &project.runner.revert_decoder;
                assert_eq!(compact.verdict(decoder), result.verdict(decoder));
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
                assert_eq!(
                    result.verdict(&project.runner.revert_decoder),
                    Some(project.replay(&fixture, case).unwrap())
                );
            }
        }
    }

    /// prank, startPrank and stopPrank by depth, a prank left unused at depth 1, and deal and warp
    /// inside a call that reverts.
    #[tokio::test(flavor = "multi_thread")]
    async fn cheatcodes_match_the_evm() {
        let project = Project::load(Path::new("fixtures/arithmetic"))
            .await
            .unwrap();
        let (_, contract) = project.test_contract("CheatsTest").unwrap();
        let fixture = project.setup("CheatsTest").unwrap();
        let contracts = project.contracts(&fixture).unwrap();
        assert_eq!(contracts.len(), 3);
        let probe = contracts
            .iter()
            .find(|contract| contract.address != fixture.address)
            .unwrap()
            .address;
        let addresses = [
            Address::ZERO,
            Address::repeat_byte(0xbe),
            fixture.address,
            probe,
            CHEATCODE_ADDRESS,
        ];
        let values = [U256::ZERO, U256::from(1), U256::MAX];
        let prank = &contract.abi.function("testFuzz_Prank").unwrap()[0];
        let scope = &contract.abi.function("testFuzz_Scope").unwrap()[0];
        let mut pranks = Vec::new();
        let mut scopes = Vec::new();
        for who in addresses {
            for mode in [0u64, 1, 2, 3, 4, 8]
                .map(U256::from)
                .into_iter()
                .chain([U256::MAX])
            {
                let arguments = [DynSolValue::Address(who), DynSolValue::Uint(mode, 256)];
                pranks.push(Bytes::from(prank.abi_encode_input(&arguments).unwrap()));
            }
            for balance in values {
                for time in values {
                    let arguments = [
                        DynSolValue::Address(who),
                        DynSolValue::Uint(balance, 256),
                        DynSolValue::Uint(time, 256),
                    ];
                    scopes.push(Bytes::from(scope.abi_encode_input(&arguments).unwrap()));
                }
            }
        }
        let world = fixture.snapshot().world();
        for (function, calldata) in [(prank, pranks), (scope, scopes)] {
            let source = translate(&contracts, fixture.address, function.selector()).unwrap();
            let module = Module::compile(&source).unwrap();
            let results = module.run(&world, &calldata, true).unwrap();
            let compact = module.run(&world, &calldata, false).unwrap();
            for ((case, result), compact) in calldata.into_iter().zip(results).zip(compact) {
                let decoder = &project.runner.revert_decoder;
                assert_eq!(compact.verdict(decoder), result.verdict(decoder));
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
                assert_eq!(
                    result.verdict(&project.runner.revert_decoder),
                    Some(project.replay(&fixture, case).unwrap())
                );
            }
        }
    }
}
