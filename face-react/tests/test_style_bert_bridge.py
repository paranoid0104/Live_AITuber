import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import style_bert_vits2_bridge as bridge


class StyleBertBridgeTests(unittest.TestCase):
    def test_voice_params_forward_tts_fields(self):
        params = bridge.style_bert_voice_params_from_body({
            "text": "夢を掴む、ためにここに立っている！",
            "speed": 1.25,
            "style": "Neutral",
            "style_weight": 5.0,
            "length": 0.85,
            "sdp_ratio": 0.5,
            "noise": 0.6,
            "noisew": 0.8,
            "intonation_scale": 1.15,
            "pitch_scale": 1.0,
            "split_interval": 0.3,
            "auto_split": True,
        })

        self.assertEqual(params["text"], "夢を掴む、ためにここに立っている！")
        self.assertEqual(params["style"], "Neutral")
        self.assertEqual(params["style_weight"], "5.0")
        self.assertEqual(params["length"], "0.85")
        self.assertEqual(params["sdp_ratio"], "0.5")
        self.assertEqual(params["noise"], "0.6")
        self.assertEqual(params["noisew"], "0.8")
        self.assertEqual(params["intonation_scale"], "1.15")
        self.assertEqual(params["pitch_scale"], "1.0")
        self.assertEqual(params["split_interval"], "0.3")
        self.assertEqual(params["auto_split"], "true")


if __name__ == "__main__":
    unittest.main()
