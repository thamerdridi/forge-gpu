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

/// Builtins without side effects. Each returns one word.
const PURE_BUILTINS: &[&str] = &[
    "add",
    "sub",
    "lt",
    "gt",
    "slt",
    "sgt",
    "eq",
    "iszero",
    "and",
    "or",
    "xor",
    "not",
    "shl",
    "shr",
    "memoryguard",
];

/// Builtins that read or change the case context. They can halt the case.
const CONTEXT_BUILTINS: &[&str] = &[
    "calldataload",
    "calldatasize",
    "callvalue",
    "mload",
    "mstore",
    "return",
    "revert",
    "stop",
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
            Statement::YulForLoop {} | Statement::YulBreak | Statement::YulContinue => {
                bail!("unsupported Yul statement: for loop")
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
        if PURE_BUILTINS.contains(&name) {
            writeln!(out, "{} = evm_{name}({});", outputs[0], values.join(", "))?;
        } else if CONTEXT_BUILTINS.contains(&name) {
            let arguments = std::iter::once("ctx".to_string())
                .chain(values)
                .chain(outputs.iter().cloned());
            writeln!(
                out,
                "evm_{name}({});",
                arguments.collect::<Vec<_>>().join(", ")
            )?;
            out.push_str(HALT_CHECK);
        } else if self.functions.contains_key(name) {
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
    use crate::{gpu::Module, reference::Project};
    use alloy_primitives::{Bytes, bytes};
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
        let results = module.run(&calldata).unwrap();
        for (case, result) in calldata.into_iter().zip(results) {
            let expected = project.replay(&fixture, case).unwrap();
            assert_eq!(
                result.verdict(&project.runner.revert_decoder),
                Some(expected)
            );
        }
        // Any other selector goes to CPU replay.
        let other = bytes!("40bcb0ea" "0000000000000000000000000000000000000000000000000000000000000001" "0000000000000000000000000000000000000000000000000000000000000002");
        let results = module.run(&[other]).unwrap();
        assert_eq!(results[0].verdict(&project.runner.revert_decoder), None);
    }
}
