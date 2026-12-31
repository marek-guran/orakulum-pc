"""Výber zostavenia PyTorchu podľa karty a skúška karty pred prvým učením."""
import json
from types import SimpleNamespace

import pytest
import torch

import karta
from orakulum_pc import learn, skuska
from orakulum_pc.desk import Desk
from orakulum_pc.net import Config, Data, Net, write

NV, UHD, ARC, RYZEN = ("10de", "2f04", "NVIDIA GeForce RTX 5070"), ("8086", "a780", "Intel(R) UHD Graphics 770"), ("8086", "e20b", "Intel(R) Arc(TM) B580 Graphics"), ("1002", "13c0", "AMD Radeon(TM) Graphics")


@pytest.mark.parametrize("name, want", [
    ("AMD Radeon RX 9070 XT", "amd-rx9000"), ("AMD Radeon RX 9060 XT", "amd-rx9000"), ("AMD Radeon AI PRO R9700", "amd-rx9000"), ("AMD Radeon RX 7900 XTX", "amd-rx7000"),
    ("AMD Radeon RX 7600M XT", "amd-rx7000"), ("AMD Radeon PRO W7800", "amd-rx7000"), ("AMD Radeon 780M Graphics", "amd-rx7000"), ("AMD Radeon(TM) 890M Graphics", "amd-ryzenai"),
    ("AMD Radeon(TM) 8060S Graphics", "amd-ryzenai"), ("AMD Radeon RX 6700 XT", "amd-rx6000"), ("AMD Radeon 680M", "amd-rx6000"),
    ("AMD Radeon RX 5700 XT", "cpu"), ("AMD Radeon(TM) Graphics", "cpu"), ("Radeon RX 580 Series", "cpu")])
def test_amd_names(name, want):
    assert karta.choose([("1002", "0000", name)]) == want


def test_stronger_card_wins():
    assert karta.choose([RYZEN, NV]) == "nvidia" and karta.choose([UHD, NV]) == "nvidia"
    assert karta.choose([UHD, ("1002", "7550", "AMD Radeon RX 9070 XT")]) == "amd-rx9000"
    assert karta.choose([ARC], [(10, 3)]) == "intel"
    assert karta.choose([UHD]) == karta.choose([]) == "cpu"


def test_windows_list():
    raw = json.dumps([{"Name": "Intel(R) Arc(TM) A770 Graphics", "PNPDeviceID": "PCI\\VEN_8086&DEV_56A0&SUBSYS_1&REV_08\\4&1"}, {"Name": "Vzdialená plocha", "PNPDeviceID": "SWD\\X"}, {"Name": None, "PNPDeviceID": None}])
    assert karta.parse(raw) == [("8086", "56a0", "Intel(R) Arc(TM) A770 Graphics")] and karta.parse("") == []
    one = json.loads(raw)[0]
    assert karta.parse(json.dumps(one)) == karta.parse(json.dumps({"value": [one], "Count": 1})) == karta.parse(raw)


def test_linux_reads_sys(tmp_path):
    def put(path, text):
        p = tmp_path / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n")

    for name, kind, vendor, device in (("0", "0x030000", "0x1002", "0x744c"), ("1", "0x020000", "0x10de", "0x0001")):
        for f, v in (("class", kind), ("vendor", vendor), ("device", device)):
            put(f"sys/bus/pci/devices/{name}/{f}", v)
    put("sys/class/kfd/kfd/topology/nodes/0/properties", "cpu_cores_count 16\ngfx_target_version 0")
    put("sys/class/kfd/kfd/topology/nodes/1/properties", "simd_count 192\ngfx_target_version 110000")
    cards, gfx = karta.linux(tmp_path)
    assert cards == [("1002", "744c", "")] and gfx == [(11, 0)] and karta.choose(cards, gfx) == "amd-rx7000"
    put("usr/lib/wsl/lib/nvidia-smi", "")
    assert karta.choose(*karta.linux(tmp_path)) == "nvidia"


def test_separate_card_before_the_one_in_processor():
    inside = SimpleNamespace(is_integrated=1, multi_processor_count=999, total_memory=64e9)
    alone = SimpleNamespace(is_integrated_gpu=False, max_compute_units=20, total_memory=12e9)
    assert learn.strength(alone) > learn.strength(inside)


def test_full_memory_is_recognised():
    assert learn.full(torch.OutOfMemoryError("x")) and learn.full(RuntimeError("level_zero: UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"))
    assert not learn.full(RuntimeError("size mismatch"))


def test_precision_and_memory_by_card(monkeypatch):
    def card(hip=None, **p):
        def info(d):
            raise RuntimeError("doesn't support querying the available free memory")
        monkeypatch.setattr(learn, "card", lambda d: (SimpleNamespace(get_device_properties=lambda d: SimpleNamespace(total_memory=10e9, **p), memory_reserved=lambda d: 0, mem_get_info=info), 0))
        monkeypatch.setattr(torch.version, "hip", hip)

    card(has_bfloat16_conversions=True)
    assert learn.precision("xpu") == torch.bfloat16 and learn.free("xpu") == 7e9
    much = learn.room(learn.Config(width=256, heads=8, layers=8), "xpu")
    card(has_bfloat16_conversions=False)
    assert learn.precision("xpu:1") == torch.float32 and 0 < learn.room(learn.Config(width=256, heads=8, layers=8), "xpu") < much
    card("7", gcnArchName="gfx1030")
    assert learn.precision("cuda") == torch.float32
    card("7", gcnArchName="gfx1201")
    assert learn.precision("cuda") == torch.bfloat16
    card(None, gcnArchName="")
    assert learn.precision("cuda") == torch.bfloat16


@pytest.mark.parametrize("kind", ["cuda", "xpu"])
@pytest.mark.parametrize("index", ["", ":1"])
def test_real_torch_functions_accept_device(kind, index, monkeypatch):
    """Verzia 1.3.0 tu padala na RTX: „Expected a torch.device with a specified index“. Podvrhnutá je len vrstva pod PyTorchom."""
    gpu, want, seen = getattr(torch, kind), int(index[1:] or 0), []
    p = SimpleNamespace(total_memory=12e9, has_bfloat16_conversions=True, gcnArchName="")

    def low(value):
        return lambda *a: seen.append(a[-1]) or value

    monkeypatch.setattr(gpu, "_lazy_init", lambda: None)
    monkeypatch.setattr(gpu.memory, "_lazy_init", lambda: None)
    monkeypatch.setattr(gpu, "is_initialized", lambda: True)
    monkeypatch.setattr(gpu.memory, "is_initialized", lambda: True)
    monkeypatch.setattr(gpu, "device_count", lambda: 2)
    monkeypatch.setattr(torch._C, f"_{kind}_setMemoryFraction", low(None), raising=False)
    monkeypatch.setattr(torch._C, f"_{kind}_memoryStats", low({"reserved_bytes": {"all": {"current": 1e9}}}), raising=False)
    monkeypatch.setattr(gpu, "_get_device_properties", low(p), raising=False)
    if kind == "cuda":
        monkeypatch.setattr(gpu, "cudart", lambda: SimpleNamespace(cudaMemGetInfo=low((8e9, 12e9))))
    else:
        monkeypatch.setattr(torch._C, "_xpu_getMemoryInfo", low((8e9, 12e9)), raising=False)
    # Dáta aj siete ostanú na procesore, sleduje sa len to, čo sa pýta karty.
    monkeypatch.setattr(learn, "Data", lambda masks, device, drum, seen: Data(masks, "cpu", drum, seen))
    monkeypatch.setattr(learn.torch, "arange", lambda *a, device=None, real=torch.arange: real(*a))
    monkeypatch.setattr(Net, "to", lambda self, device: self)
    draws = [31 << t % 30 for t in range(460)]
    s = learn.Search({"tahy": draws, "casti": [50, 400, 400, 460], "velkost": "svizna", "seed": 1}, write([Net(Config(width=8))]), kind + index)
    assert len(s.group()) > 1
    assert seen and all(int(torch.device(i).index if isinstance(i, torch.device) else i) == want for i in seen)
    assert learn.precision(kind + index) == torch.bfloat16


def test_check_passes_on_processor_and_reports_broken_card():
    assert skuska.check("cpu") == ""
    assert skuska.check("xpu") != ""


def test_bad_card_falls_back_and_good_one_is_checked_once(tmp_path, monkeypatch):
    monkeypatch.setattr(Desk, "work", lambda self: None)
    monkeypatch.setattr(learn, "devices", lambda: [("xpu", "Arc"), ("cpu", "Procesor")])
    calls, answers = [], iter(["zlá", ""])
    monkeypatch.setattr(skuska, "check", lambda d: calls.append(d) or next(answers))
    desk = Desk(tmp_path)
    assert desk.device() == "cpu" and "Arc" in desk.warning
    assert Desk(tmp_path).device() == "xpu" and Desk(tmp_path).device() == "xpu"
    assert calls == ["xpu", "xpu"]
