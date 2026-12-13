//! Optimized Yul AST as exported by solc. Unknown node forms fail deserialization.
#![allow(clippy::enum_variant_names)] // Variant names are the solc nodeType tags.

use serde::Deserialize;

#[derive(Deserialize)]
pub struct Object {
    pub name: String,
    pub code: Code,
    #[serde(rename = "subObjects", default)]
    pub sub_objects: Vec<SubObject>,
}

#[derive(Deserialize)]
#[serde(tag = "nodeType")]
pub enum SubObject {
    YulObject(Object),
    YulData {},
}

#[derive(Deserialize)]
pub struct Code {
    pub block: Block,
}

#[derive(Deserialize)]
pub struct Block {
    pub statements: Vec<Statement>,
}

#[derive(Deserialize)]
#[serde(tag = "nodeType")]
pub enum Statement {
    YulBlock(Block),
    YulVariableDeclaration {
        variables: Vec<TypedName>,
        value: Option<Expression>,
    },
    YulAssignment {
        #[serde(rename = "variableNames")]
        variable_names: Vec<Identifier>,
        value: Expression,
    },
    YulExpressionStatement {
        expression: Expression,
    },
    YulIf {
        condition: Expression,
        body: Block,
    },
    YulSwitch {
        expression: Expression,
        cases: Vec<Case>,
    },
    YulFunctionDefinition(FunctionDefinition),
    YulForLoop {
        pre: Block,
        condition: Expression,
        post: Block,
        body: Block,
    },
    YulBreak,
    YulContinue,
    YulLeave,
}

#[derive(Deserialize)]
pub struct FunctionDefinition {
    pub name: String,
    #[serde(default)]
    pub parameters: Vec<TypedName>,
    #[serde(rename = "returnVariables", default)]
    pub return_variables: Vec<TypedName>,
    pub body: Block,
}

#[derive(Deserialize)]
pub struct Case {
    pub value: CaseValue,
    pub body: Block,
}

#[derive(Deserialize)]
#[serde(untagged)]
pub enum CaseValue {
    Literal(Literal),
    Default(#[allow(dead_code)] String),
}

#[derive(Deserialize)]
#[serde(tag = "nodeType")]
pub enum Expression {
    YulFunctionCall {
        #[serde(rename = "functionName")]
        function_name: Identifier,
        arguments: Vec<Expression>,
    },
    YulIdentifier(Identifier),
    YulLiteral(Literal),
}

#[derive(Deserialize)]
pub struct Identifier {
    pub name: String,
}

#[derive(Deserialize)]
pub struct TypedName {
    pub name: String,
}

#[derive(Deserialize)]
pub struct Literal {
    pub kind: String,
    #[serde(default)]
    pub value: String,
    /// Bytes of a string literal, when solc emits them in hex.
    #[serde(rename = "hexValue")]
    pub hex_value: Option<String>,
}
