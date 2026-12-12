from wsm.labels import convert_sh17, yolo_to_box


def test_yolo_box_to_pixels():
    cls, box = yolo_to_box("10 0.5 0.5 0.2 0.4", 1000, 500)
    assert cls == 10
    assert box == (400.0, 150.0, 600.0, 350.0)


def test_box_is_clipped_to_the_image():
    _, box = yolo_to_box("0 0.05 0.5 0.2 0.2", 100, 100)
    assert box[0] == 0.0


def test_only_person_helmet_and_vest_are_kept_and_renamed():
    text = "0 0.5 0.5 0.4 0.8\n10 0.5 0.15 0.1 0.1\n16 0.5 0.4 0.3 0.2\n12 0.5 0.15 0.1 0.1\n"
    labels = [label for label, _ in convert_sh17(text, 100, 100)]
    assert labels == [1, 2, 3]  # worker, helmet, vest; head (12) dropped


def test_empty_and_tiny_boxes_are_dropped():
    text = "\n0 0.5 0.5 0.001 0.001\n"
    assert convert_sh17(text, 100, 100) == []
