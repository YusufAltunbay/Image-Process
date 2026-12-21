"""onnxruntime oturumu: plaka ve ekran modelleri ortak kullanır."""


def make_session(model_path):
    """Boşta bekleyen iş parçacıklarının işlemciyi meşgul etmesi (spinning) kapalı: açıkken iki model art arda
    çalışınca birbirini engelliyor, yüz + plaka + ekran tespiti 250 ms yerine 1400 ms sürüyordu."""
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
