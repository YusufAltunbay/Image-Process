from evaluation.wider import parse_wider_annotations, split_gt

SAMPLE = """0--Parade/a.jpg
2
10 20 30 40 0 0 0 0 0 0
5 5 4 4 2 0 0 0 1 0
0--Parade/b.jpg
0
0 0 0 0 0 0 0 0 0 0
1--Handshaking/c.jpg
1
1 2 50 60 0 0 0 1 0 0
"""


def test_parse_and_split(tmp_path):
    p = tmp_path / "gt.txt"
    p.write_text(SAMPLE)
    imgs = parse_wider_annotations(p)
    assert [i.path for i in imgs] == ["0--Parade/a.jpg", "0--Parade/b.jpg", "1--Handshaking/c.jpg"]
    assert len(imgs[0].faces) == 2 and imgs[1].faces == []
    keep, ignore = split_gt(imgs[0].faces)
    assert keep == [(10, 20, 30, 40)] and ignore == [(5, 5, 4, 4)]
    keep, ignore = split_gt(imgs[2].faces)
    assert keep == [] and ignore == [(1, 2, 50, 60)]  # invalid
