//! Reproducible fuzz inputs. The calldata of a case depends only on the campaign key, the
//! dictionary and the case ID, never on batch size or scheduling.

use alloy_dyn_abi::{DynSolType, Specifier};
use alloy_json_abi::Function;
use alloy_primitives::{Bytes, U256, keccak256};
use eyre::{Result, bail};

/// Changes whenever the draw order or the value distribution changes. A manifest with another
/// version cannot regenerate its cases.
pub const GENERATOR_VERSION: u32 = 1;

/// Philox4x32 with 10 rounds, as published with Random123.
pub fn philox(counter: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let (mut counter, mut key) = (counter, key);
    for round in 0..10 {
        if round > 0 {
            key[0] = key[0].wrapping_add(0x9E3779B9);
            key[1] = key[1].wrapping_add(0xBB67AE85);
        }
        let first = 0xD2511F53u64 * counter[0] as u64;
        let second = 0xCD9E8D57u64 * counter[2] as u64;
        counter = [
            (second >> 32) as u32 ^ counter[1] ^ key[0],
            second as u32,
            (first >> 32) as u32 ^ counter[3] ^ key[1],
            first as u32,
        ];
    }
    counter
}

pub struct Generator {
    key: [u32; 2],
    selector: [u8; 4],
    parameters: Vec<DynSolType>,
    dictionary: Vec<U256>,
    dictionary_weight: u32,
}

impl Generator {
    /// Supports static parameters of type uintN, intN, address, bool and bytesN.
    pub fn new(
        function: &Function,
        seed: U256,
        test: &str,
        dictionary: Vec<U256>,
        dictionary_weight: u32,
    ) -> Result<Self> {
        let mut parameters = Vec::new();
        for input in &function.inputs {
            let parameter = input.resolve()?;
            match parameter {
                DynSolType::Uint(_)
                | DynSolType::Int(_)
                | DynSolType::Address
                | DynSolType::Bool
                | DynSolType::FixedBytes(_) => parameters.push(parameter),
                _ => bail!("parameter type {} is not supported", input.ty),
            }
        }
        let digest = keccak256([&seed.to_be_bytes::<32>(), test.as_bytes()].concat());
        Ok(Self {
            key: [
                u32::from_be_bytes(digest[..4].try_into()?),
                u32::from_be_bytes(digest[4..8].try_into()?),
            ],
            selector: function.selector().0,
            parameters,
            dictionary,
            dictionary_weight,
        })
    }

    pub fn calldata(&self, id: u64) -> Bytes {
        let mut calldata = self.selector.to_vec();
        for (index, parameter) in self.parameters.iter().enumerate() {
            calldata
                .extend_from_slice(&self.value(parameter, id, index as u32).to_be_bytes::<32>());
        }
        Bytes::from(calldata)
    }

    /// Draw 0 picks the source, draws 1 and 2 give a full random word. Half of the random words
    /// keep only a random number of low bits, so small values are common.
    fn value(&self, parameter: &DynSolType, id: u64, argument: u32) -> U256 {
        let draw = |index| philox([id as u32, (id >> 32) as u32, argument, index], self.key);
        let choice = draw(0);
        let pick = (choice[1] as u64) | ((choice[2] as u64) << 32);
        let source = choice[0] % 100;
        let value = if source < self.dictionary_weight && !self.dictionary.is_empty() {
            self.dictionary[(pick % self.dictionary.len() as u64) as usize]
        } else if source < self.dictionary_weight + 10 {
            let boundaries = boundaries(parameter);
            boundaries[(pick % boundaries.len() as u64) as usize]
        } else {
            let limbs: Vec<u32> = [draw(1), draw(2)].concat();
            let random = U256::from_limbs(std::array::from_fn(|index| {
                limbs[2 * index] as u64 | (limbs[2 * index + 1] as u64) << 32
            }));
            if choice[3] & 1 == 0 {
                random
            } else {
                random >> ((choice[3] >> 1) % 256)
            }
        };
        coerce(parameter, value)
    }
}

fn boundaries(parameter: &DynSolType) -> Vec<U256> {
    match parameter {
        DynSolType::Uint(bits) => {
            let max = U256::MAX >> (256 - bits);
            vec![
                U256::ZERO,
                U256::from(1),
                U256::from(2),
                max - U256::from(1),
                max,
            ]
        }
        DynSolType::Int(bits) => {
            let min = U256::from(1) << (bits - 1);
            vec![
                U256::ZERO,
                U256::from(1),
                U256::MAX,
                min,
                min - U256::from(1),
            ]
        }
        _ => vec![U256::ZERO, U256::from(1), U256::MAX],
    }
}

/// Reduces a word to the canonical encoding of the parameter type.
fn coerce(parameter: &DynSolType, value: U256) -> U256 {
    match parameter {
        DynSolType::Uint(bits) => value & (U256::MAX >> (256 - bits)),
        DynSolType::Int(bits) => {
            let shift = 256 - bits;
            (alloy_primitives::I256::from_raw(value << shift) >> shift).into_raw()
        }
        DynSolType::Address => value & (U256::MAX >> 96),
        DynSolType::Bool => value & U256::from(1),
        DynSolType::FixedBytes(size) => value & !(U256::MAX >> (8 * size)),
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_dyn_abi::JsonAbiExt;

    #[test]
    fn philox_matches_random123_vectors() {
        assert_eq!(
            philox([0; 4], [0; 2]),
            [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
        );
        assert_eq!(
            philox([u32::MAX; 4], [u32::MAX; 2]),
            [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]
        );
        assert_eq!(
            philox(
                [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344],
                [0xa4093822, 0x299f31d0]
            ),
            [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1]
        );
    }

    #[test]
    fn calldata_is_canonical() {
        let function =
            Function::parse("f(uint128 a, int8 b, address c, bool d, bytes4 e, int256 f, uint8 g)")
                .unwrap();
        let dictionary = vec![U256::MAX, U256::from(0xA11CE)];
        let generator = Generator::new(&function, U256::from(1), "T:f", dictionary, 40).unwrap();
        for id in 0..10_000 {
            let calldata = generator.calldata(id);
            let values = function.abi_decode_input(&calldata[4..]).unwrap();
            assert_eq!(
                function.abi_encode_input(&values).unwrap(),
                calldata.to_vec()
            );
        }
    }
}
