"""Expected pixels and landmarks for web/test/parity.test.mjs.

Usage:  python ml/tests/make_parity_fixtures.py <portrait image>
The committed fixtures use a StyleGAN face, so nobody real is in the repo.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepfake_detector import faces, synthetic  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "web" / "test" / "fixtures" / "parity"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    face = cv2.imread(sys.argv[1])
    h, w = face.shape[:2]
    # A tilted face off centre in a wide picture: covers rotation, shrinking and borders.
    scale = 420 / max(h, w)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 17, scale)
    m[:, 2] += [420 - w / 2, 250 - h / 2]
    scene = cv2.warpAffine(face, m, (731, 487), borderMode=cv2.BORDER_REFLECT, flags=cv2.INTER_AREA)
    expected = {}
    for name, img in {"scene": scene, "large": cv2.resize(scene, None, fx=2.3, fy=2.3, interpolation=cv2.INTER_CUBIC),
                      "small": cv2.resize(scene, (293, 195), interpolation=cv2.INTER_AREA)}.items():
        found = faces.detect(img)[0]
        cv2.imwrite(str(OUT / f"{name}.png"), img)
        cv2.imwrite(str(OUT / f"{name}-face.png"), faces.align(img, found.landmarks))
        cv2.imwrite(str(OUT / f"{name}-view.png"), synthetic.view(img))
        expected[name] = {"box": found.box.tolist(), "landmarks": np.asarray(found.landmarks).tolist(), "score": found.score}
    (OUT / "expected.json").write_text(json.dumps(expected, indent=1))


if __name__ == "__main__":
    main()
