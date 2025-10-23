import asyncio, tempfile, shutil, pathlib, os


def test_harness_writes_artifacts():
    # create a temporary config copying the example config and dataset
    root = pathlib.Path(__file__).resolve().parents[1]
    td = tempfile.TemporaryDirectory()
    out_prefix = pathlib.Path(td.name) / "reports" / "it_demo"
    config = {
        'run_name': 'it_demo',
        'provider': {'kind': 'mock'},
        'io': {'dataset_path': str(root / 'datasets' / 'qa_tiny.jsonl'), 'output_prefix': str(out_prefix)},
        'prompt': {'system': 'You are concise.', 'template': 'Q: {input}\nA:'},
        'limits': {'max_samples': 2, 'timeout_s': 10},
        'load': {'batch_size': 1, 'concurrency': 1},
        'metrics': {'bleu': False, 'rougeL': False, 'normalization': 'lower_strip'},
    }
    import yaml
    cfg_path = pathlib.Path(td.name) / 'cfg.yaml'
    cfg_path.write_text(yaml.safe_dump(config), encoding='utf8')

    # run harness
    from benches.harness import run_bench
    asyncio.run(run_bench(str(cfg_path)))

    # assert artifacts exist
    assert (out_prefix.with_suffix('.jsonl')).exists()
    assert (out_prefix.with_name(out_prefix.name + '_summary.csv')).exists()
    assert (out_prefix.with_name(out_prefix.name + '_resources.csv')).exists()
    assert (out_prefix.with_name(out_prefix.name + '_report.md')).exists()
