from ragdemo.config import Settings, settings


def test_default_settings_have_expected_retrieval_params():
    assert settings.retrieval_k == 5
    assert settings.rerank_candidate_k == 20


def test_default_settings_have_expected_chroma_collection_name():
    assert settings.chroma_collection_name == "ragdemo_chunks"


def test_settings_paths_are_absolute():
    s = Settings()
    assert s.corpus_dir.is_absolute()
    assert s.chroma_dir.is_absolute()
    assert s.results_dir.is_absolute()
    assert s.queries_path.is_absolute()


def test_wikipedia_user_agent_has_sensible_default(monkeypatch):
    monkeypatch.delenv("RAGDEMO_WIKIPEDIA_USER_AGENT", raising=False)

    s = Settings()

    assert "ragdemo" in s.wikipedia_user_agent


def test_wikipedia_user_agent_reads_from_env_var(monkeypatch):
    monkeypatch.setenv("RAGDEMO_WIKIPEDIA_USER_AGENT", "custom-agent/1.0 (contact: me@example.com)")

    s = Settings()

    assert s.wikipedia_user_agent == "custom-agent/1.0 (contact: me@example.com)"
