use std::process::Command;

/// A failure in a report reproduces from its manifest alone, and a changed seed is detected.
#[test]
fn reported_failure_reproduces_by_case_id() {
    let binary = env!("CARGO_BIN_EXE_forge-gpu");
    let report = std::env::temp_dir().join(format!("forge-gpu-report-{}.json", std::process::id()));
    let test = "test/Vault.t.sol:VaultTest:testFuzz_Deposit(uint256,address)";
    let status = Command::new(binary)
        .args([
            "--root",
            "fixtures/arithmetic",
            "test",
            "--match-test",
            "testFuzz_Deposit",
        ])
        .args(["--runs", "300", "--seed", "7", "--report"])
        .arg(&report)
        .output()
        .unwrap()
        .status;
    assert_eq!(status.code(), Some(1));
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&report).unwrap()).unwrap();
    let failures = manifest["tests"][test]["failures"].as_array().unwrap();
    let failure = &failures[0];
    let id = failure["id"].as_u64().unwrap();
    let passing = (0..)
        .find(|id| failures.iter().all(|failure| failure["id"] != *id))
        .unwrap();

    let reproduce = |case: u64| {
        Command::new(binary)
            .args(["--root", "fixtures/arithmetic", "reproduce", "--report"])
            .arg(&report)
            .args(["--test", test, "--case", &case.to_string()])
            .output()
            .unwrap()
    };
    let output = reproduce(id);
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(output.status.success());
    assert!(stdout.contains(failure["calldata"].as_str().unwrap()));
    assert!(stdout.contains("unlucky amount"));
    let output = reproduce(passing);
    assert!(output.status.success());
    assert!(!String::from_utf8(output.stdout).unwrap().contains("Fail"));

    let mut changed = manifest.clone();
    changed["seed"] = serde_json::json!("0x8");
    std::fs::write(&report, serde_json::to_vec(&changed).unwrap()).unwrap();
    assert!(!reproduce(id).status.success());
    std::fs::remove_file(report).unwrap();
}
