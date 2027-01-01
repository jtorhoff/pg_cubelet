import os
import re
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir, os.pardir)
DRILL = os.path.join(ROOT, "scripts", "upgrade-drill.sh")
METAPAGE = os.path.join(ROOT, "pg_cubelet", "src", "engine", "metapage")


def found(path, pattern):
    with open(path, encoding="utf-8") as f:
        match = re.search(pattern, f.read(), re.MULTILINE)
    assert match, f"{pattern} not in {path}"
    return int(match.group(1))


def rust_const(file, name):
    return found(os.path.join(METAPAGE, file), rf"const {name}: u32 = (\d+);")


def drill_var(name):
    return found(DRILL, rf"^{name}=(\d+)$")


class DrillFormatConstants(unittest.TestCase):
    """The drill compares what a base's indexes store with what this tree writes, by constants of its own."""

    def test_format_word_is_this_trees(self):
        word = rust_const("mod.rs", "FORMAT_VERSION") + rust_const("mod.rs", "LAYOUT_VERSION") * 256
        self.assertEqual(drill_var("HEAD_FORMAT_WORD"), word)

    def test_layout_tag_is_this_trees(self):
        self.assertEqual(drill_var("HEAD_LAYOUT_TAG"), rust_const("layout.rs", "META_TAG"))


if __name__ == "__main__":
    unittest.main()
