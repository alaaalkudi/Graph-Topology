"""A synthetic metaverse edge traffic generator with injected attacks.

This is explicitly a SYNTHETIC environment, not captured traffic. Its purpose is
domain-level face validity: it produces flow records with the same schema as the
public datasets (numeric flow statistics + source/destination endpoints + a
timestamp) but with a topology and traffic mix drawn from a metaverse edge:

  * XR clients running an avatar/state-synchronisation session with an edge
    server (steady small bidirectional packets at a high rate -- the motion-to-
    photon path);
  * digital-twin / IoT telemetry sensors reporting periodically to the edge;
  * a rendering-offload channel (client -> edge large downstream, small upstream);
  * bursty scene-update multicast from the edge to clients.

Benign flows are generated per session with realistic-ish distributions; attacks
are injected as additional flows against the edge server:
  * DDoS flood on the synchronisation port (many sources, tiny inter-arrival);
  * reflection/amplification (spoofed sources, large response/request ratio);
  * reconnaissance port scan (one source, many destination ports, short flows);
  * digital-twin botnet (compromised sensors emitting high-rate uniform flows).

Features are deliberately the SAME 15 flow statistics for every flow so that a
model trained here is learning traffic shape, not a dataset fingerprint. The
generator is seeded and documented so the reviewer can regenerate it.

The point of the experiment is NOT to claim high numbers -- it is to show that the
same edge/cloud models, trained and tested on metaverse-shaped traffic with host
identifiers, behave consistently with the public-dataset findings: binary
detection is easy, the host-interaction graph carries information that a feature
graph does not, and the adaptive GNN is competitive with the tree baseline.
"""
import numpy as np

FEATURES = ['duration', 'src_pkts', 'dst_pkts', 'src_bytes', 'dst_bytes',
            'pkt_rate', 'byte_rate', 'mean_iat', 'std_iat', 'mean_pkt_size',
            'down_up_ratio', 'syn_ratio', 'uniq_dst_ports', 'resp_req_ratio', 'burstiness']
CLASSES = ['benign_sync', 'benign_telemetry', 'benign_render', 'benign_sceneupdate',
           'ddos_flood', 'reflection', 'recon_scan', 'twin_botnet']
ATTACKS = {'ddos_flood', 'reflection', 'recon_scan', 'twin_botnet'}


def _lognorm(rng, mu, sigma, n):
    return np.exp(rng.normal(mu, sigma, n))


def generate(n_windows=300, clients=40, sensors=60, seed=0, attack_prob=0.45, difficulty=0.8,
             interleave=1):
    """Return X (rows x 15), y (int class), yb (0/1), src, dst, t, window_id, classes.

    `interleave` is the number of *distinct attacks active simultaneously* in an
    attacked window (1 = the original generator). Raising it lowers window label
    purity without changing any per-flow distribution, so it separates 'the window
    is nearly one class' from 'the window contains cross-flow structure'. Each
    attack's flow count is scaled by 1/interleave so window size stays comparable.
    """
    rng = np.random.default_rng(seed)
    edge_ip = '10.0.0.1'
    rows = []
    labels = []
    src = []
    dst = []
    ts = []
    wid = []
    t0 = 0.0
    for w in range(n_windows):
        window_attack = rng.random() < attack_prob
        k_atk = max(1, min(int(interleave), len(ATTACKS)))
        atks = list(rng.choice(sorted(ATTACKS), size=k_atk, replace=False)) if window_attack else []
        scale = 1.0 / k_atk
        # ---- benign background (always present) ----
        n_sync = rng.integers(clients // 2, clients)
        for c in range(n_sync):
            ip = f'192.168.{c // 254}.{c % 254 + 2}'
            port = int(rng.integers(1024, 65535))
            dur = _lognorm(rng, 0.5, 0.4, 1)[0]
            sp = rng.poisson(rng.uniform(250,450) * dur); dp = rng.poisson(rng.uniform(230,430) * dur)
            sb = sp * rng.normal(120, 20); db = dp * rng.normal(110, 20)
            rows.append(_feat(dur, sp, dp, abs(sb), abs(db), rng, kind='sync'))
            labels.append('benign_sync'); src.append(f'{ip}:{port}'); dst.append(f'{edge_ip}:9000'); ts.append(t0); wid.append(w)
        for s_ in range(rng.integers(sensors // 2, sensors)):
            ip = f'172.16.{s_ // 254}.{s_ % 254 + 2}'
            dur = _lognorm(rng, 1.5, 0.5, 1)[0]
            sp = rng.poisson(8 * dur); dp = rng.poisson(4 * dur)
            rows.append(_feat(dur, sp, dp, abs(sp * rng.normal(80, 10)), abs(dp * rng.normal(60, 10)), rng, kind='telemetry'))
            labels.append('benign_telemetry'); src.append(f'{ip}:{int(rng.integers(1024,65535))}'); dst.append(f'{edge_ip}:1883'); ts.append(t0); wid.append(w)
        for c in range(rng.integers(3, 10)):
            ip = f'192.168.{c // 254}.{c % 254 + 2}'
            dur = _lognorm(rng, 1.0, 0.5, 1)[0]
            sp = rng.poisson(30 * dur); dp = rng.poisson(1500 * dur)
            rows.append(_feat(dur, sp, dp, abs(sp * 90), abs(dp * 1400), rng, kind='render'))
            labels.append('benign_render'); src.append(f'{ip}:{int(rng.integers(1024,65535))}'); dst.append(f'{edge_ip}:8443'); ts.append(t0); wid.append(w)
        for _ in range(rng.integers(2, 8)):
            dur = _lognorm(rng, 0.2, 0.3, 1)[0]
            dp = rng.poisson(800 * dur)
            rows.append(_feat(dur, 5, dp, 600, abs(dp * 900), rng, kind='scene'))
            labels.append('benign_sceneupdate'); src.append(f'{edge_ip}:7000'); dst.append(f'239.0.0.{int(rng.integers(1,254))}:7001'); ts.append(t0); wid.append(w)
        # ---- injected attack(s) ----
        if window_attack:
            for atk_i in atks:
                _inject(atk_i, rows, labels, src, dst, ts, wid, w, t0,
                        edge_ip, rng, difficulty, scale)
        t0 += 1.0
    X = np.array(rows, dtype=np.float32)
    lab2id = {c: i for i, c in enumerate(CLASSES)}
    y = np.array([lab2id[l] for l in labels], dtype=np.int64)
    yb = np.array([0 if l.startswith('benign') else 1 for l in labels], dtype=np.int64)
    return dict(X=X, y=y, yb=yb, src=np.array(src), dst=np.array(dst),
                t=np.array(ts), window=np.array(wid), classes=CLASSES, features=FEATURES)



def _inject(atk, rows, labels, src, dst, ts, wid, w, t0, edge_ip, rng, difficulty, scale=1.0):
    """Inject one attack into the window under construction.

    `scale` shrinks each attack's flow count so that a window carrying several
    concurrent attacks stays comparable in size to a single-attack window.
    """
    def n(a, b):
        return max(2, int(round(rng.integers(a, b) * scale)))

    if atk == 'ddos_flood':
        # a MIX of blatant high-rate flood and stealthy low-rate flood whose
        # per-flow shape overlaps benign sync; only the shared-destination
        # structure (hundreds of sources -> one port) separates the stealth part
        for _ in range(n(30, 90)):
            ip = f'{rng.integers(1,223)}.{rng.integers(0,255)}.{rng.integers(0,255)}.{rng.integers(1,255)}'
            if rng.random() < difficulty:            # stealth flow ~ benign sync
                dur = _lognorm(rng, 0.5, 0.4, 1)[0]; sp = rng.poisson(300 * dur); dp = rng.poisson(280 * dur)
                rows.append(_feat(dur, sp, dp, abs(sp*rng.normal(120,25)), abs(dp*rng.normal(110,25)), rng, kind='sync'))
            else:
                dur = _lognorm(rng, -3, 0.5, 1)[0]
                rows.append(_feat(dur, rng.integers(1,4), 0, rng.integers(40,80), 0, rng, kind='flood'))
            labels.append('ddos_flood'); src.append(f'{ip}:{int(rng.integers(1024,65535))}'); dst.append(f'{edge_ip}:9000'); ts.append(t0); wid.append(w)
    elif atk == 'reflection':
        for _ in range(n(150, 400)):
            ip = f'{rng.integers(1,223)}.{rng.integers(0,255)}.{rng.integers(0,255)}.{rng.integers(1,255)}'
            dur = _lognorm(rng, -2, 0.4, 1)[0]
            sp = rng.integers(1,3); dp = rng.integers(1,3)
            rows.append(_feat(dur, sp, dp, 60 if rng.random()>difficulty else abs(rng.normal(90,20)), rng.integers(2000,9000), rng, kind='reflection'))
            labels.append('reflection'); src.append(f'{ip}:53'); dst.append(f'{edge_ip}:{int(rng.integers(1024,65535))}'); ts.append(t0); wid.append(w)
    elif atk == 'recon_scan':
        ip = f'{rng.integers(1,223)}.{rng.integers(0,255)}.{rng.integers(0,255)}.{rng.integers(1,255)}'
        for p in rng.choice(np.arange(1,65535), size=n(150, 400), replace=False):
            dur = _lognorm(rng, -4, 0.3, 1)[0]
            rows.append(_feat(dur if rng.random()>difficulty else _lognorm(rng,1.2,0.4,1)[0], 2, rng.integers(0,2), 80, rng.integers(0,80), rng, kind='scan', uniq_ports=1))
            labels.append('recon_scan'); src.append(f'{ip}:{int(rng.integers(1024,65535))}'); dst.append(f'{edge_ip}:{int(p)}'); ts.append(t0); wid.append(w)
    elif atk == 'twin_botnet':
        n_bot = max(2, int(round(rng.integers(10, 30) * scale)))
        for b in range(n_bot):
            ip = f'172.16.{b // 254}.{b % 254 + 2}'   # compromised sensors (same subnet as telemetry)
            for _ in range(rng.integers(20, 60)):
                dur = _lognorm(rng, -1.5, 0.3, 1)[0]
                rows.append(_feat(dur, rng.integers(8,25) if rng.random()<difficulty else rng.integers(20,40), 1, rng.integers(600,2500), 40, rng, kind='botnet'))
                labels.append('twin_botnet'); src.append(f'{ip}:{int(rng.integers(1024,65535))}'); dst.append(f'{edge_ip}:9000'); ts.append(t0); wid.append(w)

def _feat(dur, sp, dp, sb, db, rng, kind='sync', uniq_ports=0):
    dur = max(float(dur), 1e-4); sp = max(int(sp), 0); dp = max(int(dp), 0)
    tot = sp + dp
    pkt_rate = tot / dur; byte_rate = (sb + db) / dur
    mean_iat = dur / max(tot, 1); std_iat = mean_iat * abs(rng.normal(1, 0.3))
    mean_pkt = (sb + db) / max(tot, 1)
    dur_ratio = (db + 1) / (sb + 1)
    syn_ratio = {'flood': 0.9, 'scan': 0.8}.get(kind, rng.uniform(0, 0.1))
    resp_req = (dp + 1) / (sp + 1)
    burst = std_iat / (mean_iat + 1e-6)
    return [dur, sp, dp, sb, db, pkt_rate, byte_rate, mean_iat, std_iat, mean_pkt,
            dur_ratio, syn_ratio, uniq_ports, resp_req, burst]


if __name__ == '__main__':
    import json, collections
    d = generate(seed=0)
    print('rows', len(d['y']), 'features', d['X'].shape[1])
    c = collections.Counter(d['classes'][i] for i in d['y'])
    print(dict(c))
    print('attack fraction', float((d['yb'] == 1).mean()))
    print('n src', len(set(d['src'])), 'n dst', len(set(d['dst'])), 'windows', d['window'].max() + 1)
