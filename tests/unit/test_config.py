from ragdemo.config import Settings, settings


def test_default_settings_have_expected_retrieval_params():
    assert settings.retrieval_k == 5
    assert settings.rerank_candidate_k == 20


def test_settings_paths_are_absolute():
    s = Settings()
    assert s.corpus_dir.is_absolute()
    assert s.chroma_dir.is_absolute()
    assert s.results_dir.is_absolute()
