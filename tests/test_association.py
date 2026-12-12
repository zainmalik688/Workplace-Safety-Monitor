from wsm.association import associate, band, share_inside

HEAD = (0.0, 0.25)
TORSO = (0.20, 0.65)


def test_head_band_is_top_quarter():
    assert band((0, 0, 100, 400), *HEAD) == (0, 0, 100, 100)


def test_share_inside():
    assert share_inside((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert share_inside((0, 0, 10, 10), (5, 0, 20, 10)) == 0.5
    assert share_inside((0, 0, 10, 10), (50, 50, 60, 60)) == 0.0


def test_helmet_on_head_is_linked():
    workers = {1: (0, 0, 100, 400)}
    helmets = [(20, 10, 80, 70)]
    assert associate(workers, helmets, *HEAD, 0.5) == {1: True}


def test_helmet_held_at_waist_is_not_linked():
    workers = {1: (0, 0, 100, 400)}
    helmets = [(20, 200, 80, 260)]
    assert associate(workers, helmets, *HEAD, 0.5) == {1: False}


def test_one_helmet_goes_to_one_worker_only():
    workers = {1: (0, 0, 100, 400), 2: (60, 0, 160, 400)}
    helmets = [(65, 10, 95, 60)]  # inside both head bands
    assert sum(associate(workers, helmets, *HEAD, 0.5).values()) == 1


def test_vest_on_torso_is_linked():
    workers = {1: (0, 0, 100, 400), 2: (300, 0, 400, 400)}
    vests = [(10, 100, 90, 240)]
    assert associate(workers, vests, *TORSO, 0.5) == {1: True, 2: False}
