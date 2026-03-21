from pathlib import Path

import pytest


SAMPLE_EXPORT_TEXT = """\
==============================================================
Guild: Test Server
Channel: general
==============================================================

[6/3/2022 7:35 PM] Deleted User
HI

[6/3/2022 7:35 PM] Deleted User
hello guys

[6/3/2022 7:36 PM] ble_p
someone post something

[6/3/2022 7:42 PM] lilikois
this is a multiline message
with a second line
and a third line

[6/3/2022 7:50 PM] quazaaar
short message

[6/3/2022 7:51 PM] _nav1_
https://cdn.discordapp.com/attachments/123/456/image.jpg

{Embed}
https://cdn.discordapp.com/attachments/123/456/image.jpg
https://media.discordapp.net/attachments/123/456/image.jpg

[6/3/2022 8:24 PM] swagkillerepicwarrior1337
final message here
"""


@pytest.fixture
def sample_export_text():
    return SAMPLE_EXPORT_TEXT


@pytest.fixture
def sample_export_file(tmp_path):
    filepath = tmp_path / "test_export.txt"
    filepath.write_text(SAMPLE_EXPORT_TEXT, encoding="utf-8")
    return str(filepath)


@pytest.fixture
def training_data_dir():
    path = Path("training_data")
    if not path.exists():
        pytest.skip("training_data directory not found")
    return path
