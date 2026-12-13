import { useMemo, useState } from "react";

import ino from "../acusense/acusense_node_v2/acusense_node_v2.ino?raw";
import trainPy from "../acusense/train_model.py?raw";
import dashPy from "../acusense/ring_spinning_ai_dashboard.py?raw";
import fakePy from "../acusense/fake_node.py?raw";
import commonPy from "../acusense/acusense_common.py?raw";
import testParser from "../acusense/tests/test_serial_parser.py?raw";
import testVelocity from "../acusense/tests/test_velocity.py?raw";
import testBundle from "../acusense/tests/test_model_bundle.py?raw";
import testAutocut from "../acusense/tests/test_autocut.py?raw";
import conftest from "../acusense/tests/conftest.py?raw";
import reqs from "../acusense/requirements.txt?raw";
import readme from "../acusense/README.md?raw";

type FileEntry = {
  path: string; // path inside the acusense/ folder
  group: string;
  desc: string;
  content: string;
};

const FILES: FileEntry[] = [
  { path: "README.md", group: "Docs", desc: "Assumptions, wiring, IDE settings, run order, limits, bench checklist", content: readme },
  { path: "acusense_node_v2/acusense_node_v2.ino", group: "Firmware", desc: "ESP32-S3 node: 1 kHz sampler, FFT velocity, safety state machine", content: ino },
  { path: "train_model.py", group: "Python", desc: "Trains acusense_model.joblib from the Kaggle CSV (+ rig logs)", content: trainPy },
  { path: "ring_spinning_ai_dashboard.py", group: "Python", desc: "Tkinter dashboard: live serial, ML, recording, controls", content: dashPy },
  { path: "fake_node.py", group: "Python", desc: "Hardware-free ESP32 emulator with 4 scenarios", content: fakePy },
  { path: "acusense_common.py", group: "Python", desc: "Shared parser, velocity reference, bundle helpers", content: commonPy },
  { path: "tests/test_serial_parser.py", group: "Tests", desc: "Serial line parser + fake node behaviour", content: testParser },
  { path: "tests/test_velocity.py", group: "Tests", desc: "Python velocity reference vs the 22.5 mm/s sine case", content: testVelocity },
  { path: "tests/test_model_bundle.py", group: "Tests", desc: "Bundle loading/validation + end-to-end training", content: testBundle },
  { path: "tests/test_autocut.py", group: "Tests", desc: "Advisory auto-cut monitor", content: testAutocut },
  { path: "tests/conftest.py", group: "Tests", desc: "Makes the project root importable", content: conftest },
  { path: "requirements.txt", group: "Docs", desc: "Python packages", content: reqs },
];

const GROUPS = ["Docs", "Firmware", "Python", "Tests"];

const STATS = [
  { k: "1 kHz", v: "accelerometer sampling, core 1 task" },
  { k: "1024", v: "sample Hann + radix-2 FFT window" },
  { k: "22.5 mm/s", v: "self-test target (±3 %)" },
  { k: "OK·WARN·CUT·FAULT", v: "local safety states" },
];

function download(name: string, text: string) {
  const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name.split("/").pop() ?? name;
  a.click();
  URL.revokeObjectURL(url);
}

export default function App() {
  const [selected, setSelected] = useState(FILES[0].path);
  const [copied, setCopied] = useState(false);
  const file = FILES.find((f) => f.path === selected) ?? FILES[0];
  const lines = useMemo(() => file.content.split("\n").length, [file]);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(file.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-200">
      <header className="border-b border-slate-800 bg-gradient-to-r from-slate-900 via-slate-900 to-cyan-950/40">
        <div className="mx-auto max-w-7xl px-6 py-6">
          <div className="flex flex-wrap items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-cyan-500/15 ring-1 ring-cyan-400/40">
              <svg viewBox="0 0 24 24" className="h-6 w-6 text-cyan-300" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round">
                <path d="M2 12h3l2-6 4 12 3-9 2 3h6" />
              </svg>
            </div>
            <div>
              <h1 className="text-xl font-semibold tracking-tight text-white">AcuSense node v2</h1>
              <p className="text-sm text-slate-400">ESP32-S3 condition monitoring for a motor / bearing test rig – firmware, training, dashboard, test tools</p>
            </div>
          </div>
          <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {STATS.map((s) => (
              <div key={s.k} className="rounded-lg border border-slate-800 bg-slate-900/70 px-4 py-3">
                <div className="font-mono text-base text-cyan-300">{s.k}</div>
                <div className="text-xs text-slate-400">{s.v}</div>
              </div>
            ))}
          </div>
          <p className="mt-4 rounded-md border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
            Student prototype – <strong>not a safety-rated system</strong>. The hardware e-stop is the only real protection; thresholds are placeholders until tuned on your rig.
          </p>
        </div>
      </header>

      <div className="mx-auto grid max-w-7xl gap-4 px-6 py-6 lg:grid-cols-[300px_1fr]">
        <nav className="space-y-4">
          {GROUPS.map((g) => (
            <div key={g}>
              <div className="mb-1 px-1 text-[11px] font-semibold uppercase tracking-wider text-slate-500">{g}</div>
              <ul className="space-y-1">
                {FILES.filter((f) => f.group === g).map((f) => {
                  const active = f.path === selected;
                  return (
                    <li key={f.path}>
                      <button
                        onClick={() => setSelected(f.path)}
                        className={`w-full rounded-md border px-3 py-2 text-left transition ${
                          active
                            ? "border-cyan-500/50 bg-cyan-500/10"
                            : "border-slate-800 bg-slate-900/60 hover:border-slate-700 hover:bg-slate-900"
                        }`}
                      >
                        <div className={`break-all font-mono text-[13px] ${active ? "text-cyan-200" : "text-slate-200"}`}>{f.path}</div>
                        <div className="mt-0.5 text-[11px] leading-snug text-slate-500">{f.desc}</div>
                      </button>
                    </li>
                  );
                })}
              </ul>
            </div>
          ))}
        </nav>

        <main className="min-w-0 overflow-hidden rounded-lg border border-slate-800 bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 bg-slate-900 px-4 py-2.5">
            <div className="min-w-0">
              <div className="truncate font-mono text-sm text-white">acusense/{file.path}</div>
              <div className="text-[11px] text-slate-500">{lines} lines</div>
            </div>
            <div className="flex gap-2">
              <button onClick={copy} className="rounded-md border border-slate-700 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-800">
                {copied ? "Copied ✓" : "Copy"}
              </button>
              <button onClick={() => download(file.path, file.content)} className="rounded-md bg-cyan-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-cyan-500">
                Download
              </button>
            </div>
          </div>
          <pre className="max-h-[75vh] overflow-auto p-4 font-mono text-[12.5px] leading-relaxed text-slate-300">
            <code>{file.content}</code>
          </pre>
        </main>
      </div>

      <footer className="mx-auto max-w-7xl px-6 pb-8 text-xs text-slate-500">
        Copy the <span className="font-mono">acusense/</span> folder to your PC, then follow <span className="font-mono">README.md</span> (run order + numbered bench-test checklist).
      </footer>
    </div>
  );
}
