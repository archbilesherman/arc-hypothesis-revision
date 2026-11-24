"""Check that the relational diagnostic uses the established dataset unchanged."""

from pathlib import Path

from scripts.diagnostics import candidate_compatibility as base
from scripts.diagnostics import relational_compatibility as relational


def test_same_dataset_and_completed_cpu_train_eval(tmp_path):
    cfg = base.read_config(Path('configs/diagnostics/relational_compatibility.yaml'))
    cfg['data'].update({
        'train_grids_per_family': 2,
        'validation_grids_per_family': 2,
        'test_grids_per_family': 2,
    })
    cfg['model'].update({
        'embedding_dim': 16, 'hidden_dim': 16,
        'relational_dim': 8, 'attention_dim': 16, 'attention_heads': 4,
    })
    cfg['training'].update({'epochs': 1, 'batch_size': 4, 'device': 'cpu'})
    cfg['output_dir'] = str(tmp_path / 'run')
    assert base.fingerprint(base.make_splits(cfg)['test']) == base.fingerprint(
        relational.base.make_splits(cfg)['test']
    )
    output = relational.train(cfg)
    metrics = relational.evaluate(output / 'best.pt', 'cpu')
    assert metrics['test']['examples'] == 8
    assert 0 <= metrics['test']['accuracy'] <= 1
    assert 0 <= metrics['test']['paired_ranking_accuracy'] <= 1
