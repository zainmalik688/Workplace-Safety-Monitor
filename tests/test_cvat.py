import pytest

from wsm.cvat import boxes_by_frame, parse_tracks, worker_outcomes

XML = """<?xml version="1.0" encoding="utf-8"?>
<annotations>
  <version>1.1</version>
  <track id="0" label="worker" source="manual">
    <box frame="0" outside="0" occluded="0" keyframe="1" xtl="10" ytl="20" xbr="60" ybr="220" z_order="0">
      <attribute name="outcome">missing_helmet</attribute>
    </box>
    <box frame="1" outside="0" occluded="1" keyframe="0" xtl="12" ytl="20" xbr="62" ybr="220" z_order="0">
      <attribute name="outcome">missing_helmet</attribute>
    </box>
    <box frame="2" outside="1" occluded="0" keyframe="1" xtl="12" ytl="20" xbr="62" ybr="220" z_order="0">
      <attribute name="outcome">missing_helmet</attribute>
    </box>
  </track>
  <track id="1" label="vest" source="manual">
    <box frame="0" outside="0" occluded="0" keyframe="1" xtl="15" ytl="60" xbr="55" ybr="120" z_order="0"/>
  </track>
</annotations>
"""


def test_tracks_are_read_and_outside_boxes_dropped():
    tracks = parse_tracks(XML)
    worker = tracks[0]
    assert worker["label"] == "worker"
    assert [b["frame"] for b in worker["boxes"]] == [0, 1]
    assert worker["boxes"][1]["occluded"] is True
    assert worker["boxes"][0]["box"] == (10.0, 20.0, 60.0, 220.0)


def test_boxes_by_frame_and_outcomes():
    tracks = parse_tracks(XML)
    assert boxes_by_frame(tracks, "worker") == {0: {0: (10.0, 20.0, 60.0, 220.0)}, 1: {0: (12.0, 20.0, 62.0, 220.0)}}
    assert worker_outcomes(tracks) == {0: "missing_helmet"}


def test_misspelt_outcome_is_an_error():
    with pytest.raises(ValueError):
        worker_outcomes(parse_tracks(XML.replace("missing_helmet", "no helmet")))
