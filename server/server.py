import sys
from pathlib import Path

import json

import torch
import numpy as np
from http.server import HTTPServer, BaseHTTPRequestHandler
from hushview_data import to_ronin_features, make_windows
from writetrace_supp import TRACE_FILES, BadRequest, session_from_payload, append_both, insert_pauses, save_raw
from heading_supp import compass_north
from drawmap_supp import draw_maps
from heatmap_supp import render_heatmaps
from urllib.parse import urlsplit, parse_qs

#models and stuff
from model_resnet1d import ResNet1D, BasicBlock1D, FCOutputModule  # noqa: E402
from models import Generator

def want_trim(query: dict) -> bool:
    """?trim=1: cut freak-drift traces against the consensus before mapping (trim_drift.py)"""
    return query.get('trim', ['0'])[0].lower() in ('1', 'true', 'yes')


def trace_query(query: dict) -> tuple[int | None, int, float | None]:
    """?n=, ?start=, ?cutoff= -> (n or None, start, cutoff seconds or None); ValueError (-> 400) if malformed"""
    n = int(query['n'][0]) if 'n' in query else None
    start = int(query['start'][0]) if 'start' in query else 0
    cutoff = float(query['cutoff'][0]) if 'cutoff' in query else None
    if cutoff is not None and not cutoff > 0:     # also rejects nan
        raise ValueError(f"cutoff must be > 0 seconds, got {query['cutoff'][0]}")
    return n, start, cutoff


class SimpleHTTPRequestHandler(BaseHTTPRequestHandler):

    #models
    RoNIN = ResNet1D(
        6,
        2,
        BasicBlock1D,
        [2, 2, 2, 2],
        base_plane=64,
        output_block=FCOutputModule,
        kernel_size=3,
        fc_dim=512,
        in_dim=200 // 32 + 1,
        dropout=0.5,
        trans_planes=128
    )
    ckpt = torch.load(Path(__file__).parent / "checkpoint_gsn_latest.pt", map_location="cpu", weights_only=False)
    RoNIN.load_state_dict(ckpt["model_state_dict"])
    RoNIN.eval()

    AptGan = Generator(
        in_ch=5,
        out_ch=1,
        ch=64,
        n_blocks=6
    )
    apt_ckpt = torch.load(Path(__file__).parent / "aptgan_best.pt", map_location="cpu", weights_only=False)
    AptGan.load_state_dict(apt_ckpt["G"])
    AptGan.eval()


    def do_GET(self):
        body = b'hello world'
        self.send_response(200)
        self.send_header('Content-Type', 'text/plain; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path == '/write_trace':
            self.write_trace()
        elif url.path == '/draw_map':
            self.draw_map(parse_qs(url.query))
        elif url.path == '/render_heatmap':
            self.render_heatmap(parse_qs(url.query))
        else:
            self.send_error(404)

    def draw_map(self, query: dict):
        # Optional ?n=<int>: use traces up to (not including) index n; no n means all of them.
        # Optional ?start=<int>: first trace index to use (default 0), so ?start=17&n=26 is traces[17:26].
        # Optional ?trim=1: trim freak-drift traces against the consensus first (trim_drift.py).
        # Optional ?cutoff=<seconds>: cut every trace after that much recorded walking time (crude backoff;
        #   inserted rest pauses don't count). Files get a _c<seconds> tag, e.g. aptgan_20_c90_fixed.png.
        # Always draws two maps with the same pipeline: aptgan_*_fixed (compass) and aptgan_*_unfixed (line fit).
        try:
            n, start, cutoff = trace_query(query)
            result = draw_maps(self.AptGan, n, trim=want_trim(query), start=start, cutoff_s=cutoff)
        except ValueError as e:
            self.send_json(400, {"error": str(e)})
            return
        for r in result.values():
            print(f"drew {r['variant']} map from traces {r['start']}-{r['n'] - 1} -> aptgans/{r['png']}")
        self.send_json(200, result)

    def render_heatmap(self, query: dict):
        # Optional ?n=<int>: use traces up to (not including) index n; no n means all of them.
        # Optional ?start=<int>: first trace index to use (default 0), so ?start=17&n=26 is traces[17:26].
        # Optional ?trim=1: trim freak-drift traces against the consensus first (trim_drift.py).
        # Optional ?cutoff=<seconds>: cut every trace after that much recorded walking time (crude backoff;
        #   inserted rest pauses don't count). Files get a _c<seconds> tag, e.g. aptgan_20_c90_fixed.png.
        # Optional ?t=<seconds>: playback time. All walks start together at t = 0; each walker still recording
        #   is placed where they are at t (rest pauses included, finished walks have left). Without it, each
        #   walker is at their walk's last position. Files get a _t<seconds> tag, e.g. heatmap_52_t300_fixed.png.
        try:
            n, start, cutoff = trace_query(query)
            t = float(query['t'][0]) if 't' in query else None
            if t is not None and not 0 <= t < float('inf'):    # also rejects nan
                raise ValueError(f"t must be >= 0 seconds, got {query['t'][0]}")
            result = render_heatmaps(self.AptGan, n, trim=want_trim(query), start=start, cutoff_s=cutoff, t_s=t)
        except ValueError as e:
            self.send_json(400, {"error": str(e)})
            return
        for r in result.values():
            print(f"rendered {r['variant']} heatmap from traces {r['start']}-{r['n'] - 1} -> heatmaps/{r['png']}")
        self.send_json(200, result)

    def write_trace(self):
        length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(length)

        try:
            s = session_from_payload(body)
            t, feat = to_ronin_features(s)  # upscale features to 200hz
            windows, starts = make_windows(feat)  # create windows to feed to resnet
        except (BadRequest, ValueError) as e:
            # ValueError also covers make_windows rejecting a recording shorter than one window
            self.send_json(400, {"error": str(e)})
            return

        with torch.no_grad():
            vel = self.RoNIN(torch.from_numpy(windows)).numpy()

        pos = np.cumsum(vel * (10 / 200), axis=0)  # one position per window = 20 Hz

        # Timestamp each window by its last sample (RoNIN-style labelling).
        t_pos = t[starts + windows.shape[-1] - 1]

        # 20 Hz -> 10 Hz
        pos_10hz = pos[::2]
        t_10hz = t_pos[::2]

        # compass north in RoNIN's frame (after RoNIN: its input is untouched); None if no usable magnetometer
        compass = compass_north(s.device_motion, t_pos)

        # stand still for 1-3 min at each "Mark rest" press
        t_10hz, pos_10hz, pauses = insert_pauses(t_10hz, pos_10hz, s.rest_t, hz=10)

        # same trace to traces_fixed.npz (with the compass angle) and traces_unfixed.npz (line fit only)
        idx = append_both(t_10hz, pos_10hz, north=compass["north"] if compass else None)
        raw = save_raw(body, idx, s.name)
        print(f"saved trace {idx} ({s.name}): {len(pos_10hz)} points, {len(pauses)} pauses, "
              f"compass {'%.0f%% clean' % (100 * compass['used_frac']) if compass else 'none'} "
              f"-> {' + '.join(p.name for p in TRACE_FILES.values())}, raw -> {raw.parent.name}/{raw.name}")

        self.send_json(200, {"trace_index": idx, "name": s.name, "points": len(pos_10hz),
                             "duration_s": float(t_10hz[-1] - t_10hz[0]), "pauses": pauses,
                             "compass": compass})

    def send_json(self, status: int, obj: dict):
        out = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def run(server_class=HTTPServer, handler_class=SimpleHTTPRequestHandler, port=8080):
    server_address = ('', port)
    httpd = server_class(server_address, handler_class)
    print(f'starting server on port {port}')
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print('stopping server')
        httpd.server_close()


if __name__ == '__main__':
    run(port=int(sys.argv[1]) if len(sys.argv) > 1 else 8080)   # python3 server.py [port]
