"""路径守卫单测：直接调 validate_kb_path（不经过 HTTP）。"""

from __future__ import annotations

import pytest

from app.pathguard import PathGuardError, validate_kb_path


def test_valid_subdir_via_env(kb_root):
    path = validate_kb_path(str(kb_root / "demo"))
    assert path == str(kb_root / "demo")


def test_valid_subdir_explicit_root_with_trailing_slash(kb_root):
    path = validate_kb_path(str(kb_root / "demo"), kb_root=str(kb_root) + "/")
    assert path == str(kb_root / "demo")


def test_trailing_slash_and_slashes_normalized(kb_root):
    path = validate_kb_path(str(kb_root) + "//demo/")
    assert path == str(kb_root / "demo")


@pytest.mark.parametrize(
    ("make_path", "reason"),
    [
        (lambda r: "", "路径不能为空"),
        (lambda r: "   ", "路径不能为空"),
        (lambda r: None, "路径不能为空"),
        (lambda r: "docs/demo", "绝对路径"),
        (lambda r: "/etc", "之下"),
        (lambda r: f"{r}/../etc", ".."),
        (lambda r: f"{r}/./demo/../..", ".."),
        (lambda r: f"{r}/nope", "目录不存在"),
        (lambda r: str(r), "根目录本身"),
        (lambda r: f"{r}/escape", "符号链接"),
    ],
    ids=["empty", "blank", "none", "relative", "etc", "dotdot", "dotdot2", "missing", "root-itself", "symlink"],
)
def test_invalid_paths(kb_root, make_path, reason):
    with pytest.raises(PathGuardError) as excinfo:
        validate_kb_path(make_path(str(kb_root)), kb_root=str(kb_root))
    assert reason in str(excinfo.value)


def test_symlink_inside_root_is_allowed(kb_root):
    link = kb_root / "alias"
    link.symlink_to(kb_root / "demo")
    path = validate_kb_path(str(link), kb_root=str(kb_root))
    assert path == str(link)


def test_file_path_is_rejected(kb_root):
    with pytest.raises(PathGuardError, match="不是目录"):
        validate_kb_path(str(kb_root / "demo" / "a.md"), kb_root=str(kb_root))


def test_broken_symlink_is_rejected(kb_root):
    link = kb_root / "broken"
    link.symlink_to(kb_root / "missing-target")
    with pytest.raises(PathGuardError) as excinfo:
        validate_kb_path(str(link), kb_root=str(kb_root))
    assert "目录不存在" in str(excinfo.value)
