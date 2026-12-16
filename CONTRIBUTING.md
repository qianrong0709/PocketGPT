# Contributing to PocketGPT

Search existing issues first. For a bug, include a minimal public example, command, Python version and whether you used a stored vector or pocket PDB. For a larger change, describe the intended workflow before implementing it.

Show the expected and observed output on a public or synthetic example.

### Local checks

Run from the repository root with Python 3.11.

```sh
python -m unittest discover -s tests -p test_portable_slurm.py
PYTHONPATH=tests python -m unittest test_bundled_model.BundledModelTests.test_model_matches_manifest_and_checksum_file test_bundled_model.BundledModelTests.test_default_model_is_verified_without_network
```

These checks cover checkpoint integrity and portable job scripts. Model inference requires the full runtime described in the README.

Submit a focused pull request with the commands you ran, results and remaining limitations. Use only redistributable examples. Do not attach private research data or credentials.
