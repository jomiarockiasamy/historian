"""Unit tests for git_extractor."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import git
import pytest

from historian.git_extractor import (
    CommitRecord,
    commit_touches_path_filter,
    extract_commit,
    extract_commits,
    group_files,
    is_noise,
    list_tags,
    resolve_ref,
)


def _init_repo(path) -> git.Repo:
    repo = git.Repo.init(path)
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test Author")
        cfg.set_value("user", "email", "test@example.com")
    return repo


def _commit(
    repo: git.Repo,
    message: str,
    files: dict[str, str],
    when: datetime | None = None,
) -> git.Commit:
    for rel_path, content in files.items():
        abs_path = Path(repo.working_dir) / rel_path
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_text(content, encoding="utf-8")
        repo.index.add([rel_path])

    if when is None:
        return repo.index.commit(message)

    date_str = when.strftime("%Y-%m-%d %H:%M:%S +0000")
    with repo.git.custom_environment(GIT_COMMITTER_DATE=date_str):
        repo.git.commit("-m", message, f"--date={date_str}")
    return repo.head.commit


@pytest.fixture
def sample_repo(tmp_path):
    """Create a repo with 3 commits and 2 tags."""
    repo = _init_repo(tmp_path)
    base = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

    c1 = _commit(
        repo,
        "Initial docs and java",
        {
            "README.md": "# Project\n",
            "src/App.java": "public class App {}\n",
        },
        when=base,
    )
    repo.create_tag("v0.1.0", ref=c1)

    c2 = _commit(
        repo,
        "Update lockfile only",
        {
            "package-lock.json": '{"lockfileVersion": 1}\n',
        },
        when=base + timedelta(days=1),
    )
    repo.create_tag("v0.2.0", ref=c2)

    _commit(
        repo,
        "Add frontend code",
        {
            "src/App.js": "export default function App() { return null; }\n",
            "config/app.yml": "name: demo\n",
        },
        when=base + timedelta(days=2),
    )

    return repo


def test_group_files_buckets_by_extension():
    paths = [
        "src/Main.java",
        "web/index.js",
        "pages/home.jsp",
        "config/app.yml",
        "settings.json",
        "README.md",
        "notes.txt",
        "Dockerfile",
    ]

    groups = group_files(paths)

    assert groups["java"] == ["src/Main.java"]
    assert groups["js"] == ["web/index.js"]
    assert groups["jsp"] == ["pages/home.jsp"]
    assert set(groups["config"]) == {"config/app.yml", "settings.json"}
    assert set(groups["docs"]) == {"README.md", "notes.txt"}
    assert groups["other"] == ["Dockerfile"]


def test_resolve_ref_accepts_sha_branch_and_tag(sample_repo):
    repo_path = str(sample_repo.working_dir)
    head_sha = sample_repo.head.commit.hexsha
    tag_sha = sample_repo.tags["v0.1.0"].commit.hexsha

    assert resolve_ref(repo_path, head_sha) == head_sha
    assert resolve_ref(repo_path, "HEAD") == head_sha
    assert resolve_ref(repo_path, "v0.1.0") == tag_sha


def test_resolve_ref_accepts_iso_date(sample_repo):
    repo_path = str(sample_repo.working_dir)

    resolved = resolve_ref(repo_path, "2024-01-02")
    assert resolved == sample_repo.tags["v0.2.0"].commit.hexsha


def test_extract_commits_oldest_first_between_refs(sample_repo):
    repo_path = str(sample_repo.working_dir)
    commits = extract_commits(repo_path, "v0.1.0", "HEAD")

    assert len(commits) == 2
    assert commits[0].message == "Update lockfile only"
    assert commits[1].message == "Add frontend code"
    assert commits[0].date <= commits[1].date


def test_extract_commits_includes_diffs_and_file_groups(sample_repo):
    repo_path = str(sample_repo.working_dir)
    commits = extract_commits(repo_path, "v0.1.0", "HEAD")
    latest = commits[-1]

    assert "src/App.js" in latest.files_changed
    assert "config/app.yml" in latest.files_changed
    assert latest.file_groups["js"] == ["src/App.js"]
    assert latest.file_groups["config"] == ["config/app.yml"]
    assert "export default function App" in latest.diff_text


def test_is_noise_lockfile_only_commit(sample_repo):
    repo_path = str(sample_repo.working_dir)
    lockfile_commit = extract_commits(repo_path, "v0.1.0", "v0.2.0")[0]

    assert lockfile_commit.files_changed == ["package-lock.json"]
    assert is_noise(lockfile_commit) is True
    assert lockfile_commit.noise is True


def test_is_noise_real_code_commit(sample_repo):
    repo_path = str(sample_repo.working_dir)
    code_commit = extract_commits(repo_path, "v0.2.0", "HEAD")[0]

    assert is_noise(code_commit) is False
    assert code_commit.noise is False


def test_is_noise_whitespace_only_diff():
    record = CommitRecord(
        sha="abc123",
        author="Test <test@example.com>",
        date=datetime.now(timezone.utc),
        message="Format whitespace",
        files_changed=["src/App.java"],
        diff_text=(
            "--- a/src/App.java\n"
            "+++ b/src/App.java\n"
            "@@ -1 +1 @@\n"
            "-public class App {\n"
            "+public class App{\n"
        ),
        file_groups={"java": ["src/App.java"]},
    )

    assert is_noise(record) is True


def test_is_noise_generated_dir_paths():
    record = CommitRecord(
        sha="abc123",
        author="Test <test@example.com>",
        date=datetime.now(timezone.utc),
        message="Build output",
        files_changed=["dist/bundle.js", "target/classes/App.class"],
        diff_text="diff content",
        file_groups={"other": ["dist/bundle.js", "target/classes/App.class"]},
    )

    assert is_noise(record) is True


def test_list_tags_sorted_by_commit_date(sample_repo):
    repo_path = str(sample_repo.working_dir)

    assert list_tags(repo_path) == ["v0.1.0", "v0.2.0"]


def test_resolve_ref_unknown_raises(sample_repo):
    repo_path = str(sample_repo.working_dir)

    with pytest.raises(ValueError, match="Unknown ref"):
        resolve_ref(repo_path, "does-not-exist")


def test_extract_commit_by_sha(sample_repo):
    repo_path = str(sample_repo.working_dir)
    head_sha = sample_repo.head.commit.hexsha

    record = extract_commit(repo_path, head_sha)

    assert record.sha == head_sha
    assert record.message


def test_commit_touches_path_filter_matches_prefixes():
    files = ["src/main/App.java", "docs/readme.md", "web/index.js"]

    assert commit_touches_path_filter(files, ["src/main/"]) is True
    assert commit_touches_path_filter(files, ["src/"]) is True
    assert commit_touches_path_filter(files, ["web/"]) is True
    assert commit_touches_path_filter(files, ["src/main"]) is True
    assert commit_touches_path_filter(files, ["config/"]) is False
    assert commit_touches_path_filter(files, []) is True


def test_extract_commits_path_filter_limits_to_matching_commits(sample_repo):
    repo_path = str(sample_repo.working_dir)

    all_commits = extract_commits(repo_path, "v0.1.0", "HEAD")
    src_commits = extract_commits(repo_path, "v0.1.0", "HEAD", path_filters=["src/"])

    assert len(all_commits) == 2
    assert len(src_commits) == 1
    assert src_commits[0].message == "Add frontend code"
    assert any(path.startswith("src/") for path in src_commits[0].files_changed)


def test_extract_commits_path_filter_can_return_empty(sample_repo):
    repo_path = str(sample_repo.working_dir)

    commits = extract_commits(repo_path, "v0.1.0", "HEAD", path_filters=["pages/"])

    assert commits == []
