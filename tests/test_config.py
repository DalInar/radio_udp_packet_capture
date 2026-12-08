import pytest

from vrtcap.config import Config


def test_real_format_doubles_samples_per_packet():
    cplx, real = Config(), Config(payload_format="int16_real_le")
    assert cplx.payload_components == 2 and cplx.payload.is_complex
    assert real.payload_components == 1 and not real.payload.is_complex
    assert real.payload_dtype == "<i2"
    assert real.max_samples_per_packet == 2 * cplx.max_samples_per_packet


def test_unknown_payload_format_rejected():
    with pytest.raises(ValueError, match="payload_format"):
        Config.from_dict({"payload_format": "int8_real"})
