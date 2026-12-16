import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart2,
  Cpu,
  Database,
  Loader2,
  Sliders,
  Upload,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiGet, apiPost, apiUpload } from "../lib/api";
import { Badge, GlassCard, LoadingPanel, SectionHeader, StatCard } from "../components/UI";

export function SensorPage() {
  const [data, setData] = useState<any | null>(null);
  const [datasetId, setDatasetId] = useState<string>("Occupancy_Estimation.csv");
  const [testPct, setTestPct] = useState<number>(20);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Manual Predictor State
  const [inputs, setInputs] = useState({
    temp_avg: 25.5,
    light_avg: 20.0,
    sound_avg: 0.1,
    S5_CO2: 450.0,
    S5_CO2_Slope: 0.0,
    pir_any: false,
    hour: 12,
  });
  const [predResult, setPredResult] = useState<any | null>(null);
  const [predicting, setPredicting] = useState(false);

  const loadData = async (ds = datasetId, pct = testPct) => {
    const res = await apiGet<any>(
      `/api/sensor/overview?dataset_id=${encodeURIComponent(ds)}&test_pct=${pct}`
    );
    setData(res);
  };

  useEffect(() => {
    loadData()
      .catch((e) => setErrorMsg(e.message))
      .finally(() => setLoading(false));
  }, []);

  const handleTestPctChange = async (pct: number) => {
    setTestPct(pct);
    try {
      await loadData(datasetId, pct);
    } catch (e: any) {
      setErrorMsg(e.message);
    }
  };

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const ext = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
    if (![".csv", ".xlsx", ".xls"].includes(ext)) {
      setErrorMsg(`Unsupported sensor dataset format '${ext}'. Allowed: CSV, XLSX, XLS.`);
      e.target.value = "";
      return;
    }
    if (file.size > 100 * 1024 * 1024) {
      setErrorMsg("Sensor file exceeds the 100 MB upload limit.");
      e.target.value = "";
      return;
    }
    setUploading(true);
    setErrorMsg(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      const res = await apiUpload<any>("/api/sensor/upload", fd);
      setDatasetId(res.dataset_id);
      await loadData(res.dataset_id, testPct);
    } catch (err: any) {
      setErrorMsg(err.message);
    } finally {
      setUploading(false);
    }
  };

  const handlePredict = async (overrideInputs?: typeof inputs) => {
    const payload = overrideInputs || inputs;
    setPredicting(true);
    setErrorMsg(null);
    try {
      const res = await apiPost<any>("/api/sensor/predict", payload);
      setPredResult(res);
    } catch (err: any) {
      setErrorMsg(err.message);
    } finally {
      setPredicting(false);
    }
  };

  if (loading) return <LoadingPanel label="Loading Sensor dataset and Random Forest models..." />;
  if (!data) return <GlassCard>Failed to load Sensor Intelligence module.</GlassCard>;

  const ev = data.evaluation;
  const cm = ev.confusion_matrix || [[0, 0], [0, 0]];

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Sensor Intelligence"
        subtitle="Dataset-Based Analysis (UCI Room Occupancy Estimation — offline CSV/Excel analytics & Random Forest inference; no live hardware stream)."
        right={
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant="amber">Dataset-Based Analysis</Badge>
            <Badge variant="emerald">RF Accuracy: {(ev.accuracy * 100).toFixed(1)}%</Badge>
          </div>
        }
      />

      {errorMsg && (
        <GlassCard role="alert" className="border-rose-500/40 bg-rose-500/10 text-sm text-rose-300">
          {errorMsg}
        </GlassCard>
      )}

      {/* KPIs */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Total Sensor Records"
          value={data.counts.total_records.toLocaleString()}
          sub={`${data.date_range.start.slice(0, 10)} → ${data.date_range.end.slice(0, 10)}`}
          icon={Database}
          accent="from-emerald-500 to-teal-600"
        />
        <StatCard
          label="Sensor Modalities"
          value="5 Types"
          sub="Temp, Light, Sound, CO2 (+Slope), PIR"
          icon={Activity}
          accent="from-cyan-500 to-blue-600"
        />
        <StatCard
          label="Occupancy RF Accuracy"
          value={`${(ev.accuracy * 100).toFixed(1)}%`}
          sub={`Recall ${(ev.recall_occupied * 100).toFixed(1)}% · F1 ${(ev.f1_occupied * 100).toFixed(1)}%`}
          icon={Cpu}
          accent="from-violet-500 to-indigo-600"
        />
        <StatCard
          label="Threshold Observations"
          value={data.counts.anomaly_categories_triggered}
          sub={`Occupied rate: ${data.summary_stats.occupied_rate_pct}%`}
          icon={AlertTriangle}
          accent="from-amber-500 to-orange-600"
        />
      </div>

      {/* Dataset Selector & Upload + Summary Stats */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <GlassCard className="lg:col-span-5 space-y-4">
          <h3 className="text-base font-bold text-[var(--text-primary)]">
            Dataset Selection & Upload
          </h3>
          <div className="space-y-2 text-xs">
            <label className="block text-[var(--text-muted)]">Active Dataset</label>
            <select
              value={datasetId}
              onChange={(e) => {
                setDatasetId(e.target.value);
                loadData(e.target.value, testPct);
              }}
              className="w-full rounded-xl border border-[var(--border-glass)] bg-[var(--bg-secondary)] px-3 py-2"
            >
              {(data.available_datasets || []).map((ds: string) => (
                <option key={ds} value={ds}>
                  {ds}
                </option>
              ))}
            </select>
          </div>

          <label className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border border-dashed border-emerald-500/40 bg-emerald-500/5 p-5 text-center hover:bg-emerald-500/10 transition">
            {uploading ? (
              <Loader2 className="h-6 w-6 animate-spin text-emerald-400" />
            ) : (
              <Upload className="h-6 w-6 text-emerald-400" />
            )}
            <span className="mt-2 text-xs font-semibold text-[var(--text-primary)]">
              Upload Sensor CSV / Excel (.csv, .xlsx)
            </span>
            <span className="text-[11px] text-[var(--text-muted)]">
              Requires S1–S4 Temp/Light/Sound, S5_CO2, S6/S7_PIR, Room_Occupancy_Count
            </span>
            <input
              type="file"
              accept=".csv,.xlsx,.xls"
              className="hidden"
              onChange={handleUpload}
            />
          </label>

          <div className="grid grid-cols-2 gap-2.5 text-xs">
            <div className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-2.5">
              <div className="text-[var(--text-muted)]">Avg Temperature</div>
              <div className="font-bold text-sm">{data.summary_stats.temp_avg.mean} °C</div>
              <div className="text-[10px] text-[var(--text-muted)]">
                {data.summary_stats.temp_avg.min} – {data.summary_stats.temp_avg.max} °C
              </div>
            </div>
            <div className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-2.5">
              <div className="text-[var(--text-muted)]">Avg CO2</div>
              <div className="font-bold text-sm">{data.summary_stats.S5_CO2.mean} ppm</div>
              <div className="text-[10px] text-[var(--text-muted)]">
                {data.summary_stats.S5_CO2.min} – {data.summary_stats.S5_CO2.max} ppm
              </div>
            </div>
            <div className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-2.5">
              <div className="text-[var(--text-muted)]">Avg Light</div>
              <div className="font-bold text-sm">{data.summary_stats.light_avg.mean}</div>
            </div>
            <div className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-2.5">
              <div className="text-[var(--text-muted)]">Avg Sound</div>
              <div className="font-bold text-sm">{data.summary_stats.sound_avg.mean}</div>
            </div>
          </div>
        </GlassCard>

        {/* Manual Predictor */}
        <GlassCard className="lg:col-span-7 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Sliders className="h-4 w-4 text-emerald-400" />
              <h3 className="text-base font-bold text-[var(--text-primary)]">
                Manual Occupancy Predictor (occupancy_rf.pkl)
              </h3>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {Object.entries(data.presets || {}).map(([name, vals]: any) => (
                <button
                  key={name}
                  onClick={() => {
                    setInputs(vals);
                    handlePredict(vals);
                  }}
                  className="rounded-full border border-[var(--border-glass)] bg-white/5 px-2.5 py-1 text-[11px] hover:border-emerald-400/50 cursor-pointer"
                >
                  {name}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 text-xs">
            <label>
              temp_avg: <b>{inputs.temp_avg} °C</b>
              <input
                type="range"
                min="24"
                max="30"
                step="0.1"
                value={inputs.temp_avg}
                onChange={(e) => setInputs({ ...inputs, temp_avg: Number(e.target.value) })}
                className="w-full"
              />
            </label>
            <label>
              light_avg: <b>{inputs.light_avg}</b>
              <input
                type="range"
                min="0"
                max="300"
                step="1"
                value={inputs.light_avg}
                onChange={(e) => setInputs({ ...inputs, light_avg: Number(e.target.value) })}
                className="w-full"
              />
            </label>
            <label>
              sound_avg: <b>{inputs.sound_avg}</b>
              <input
                type="range"
                min="0"
                max="4"
                step="0.02"
                value={inputs.sound_avg}
                onChange={(e) => setInputs({ ...inputs, sound_avg: Number(e.target.value) })}
                className="w-full"
              />
            </label>
            <label>
              S5_CO2: <b>{inputs.S5_CO2} ppm</b>
              <input
                type="range"
                min="300"
                max="1300"
                step="5"
                value={inputs.S5_CO2}
                onChange={(e) => setInputs({ ...inputs, S5_CO2: Number(e.target.value) })}
                className="w-full"
              />
            </label>
            <label>
              S5_CO2_Slope: <b>{inputs.S5_CO2_Slope}</b>
              <input
                type="range"
                min="-7"
                max="9"
                step="0.1"
                value={inputs.S5_CO2_Slope}
                onChange={(e) => setInputs({ ...inputs, S5_CO2_Slope: Number(e.target.value) })}
                className="w-full"
              />
            </label>
            <div className="flex items-center justify-between gap-2">
              <label className="flex items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={inputs.pir_any}
                  onChange={(e) => setInputs({ ...inputs, pir_any: e.target.checked })}
                />
                Motion (PIR)
              </label>
              <label className="flex items-center gap-1">
                Hr:
                <input
                  type="number"
                  min="0"
                  max="23"
                  value={inputs.hour}
                  onChange={(e) => setInputs({ ...inputs, hour: Number(e.target.value) })}
                  className="w-14 rounded-lg border border-[var(--border-glass)] bg-white/5 px-2 py-1"
                />
              </label>
            </div>
          </div>

          <button
            onClick={() => handlePredict()}
            disabled={predicting}
            className="rounded-xl bg-gradient-to-r from-emerald-600 to-teal-600 px-5 py-2.5 text-xs font-semibold text-white cursor-pointer"
          >
            {predicting ? "Predicting..." : "Run Occupancy Prediction"}
          </button>

          {predResult && (
            <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 p-3 text-xs flex flex-wrap items-center justify-between gap-4">
              <div>
                <div className="text-base font-bold text-[var(--text-primary)]">
                  {predResult.label} · Predicted People: {predResult.predicted_people_count}
                </div>
                <div className="text-[var(--text-secondary)]">
                  Confidence: {(predResult.confidence * 100).toFixed(1)}% · P(Occupied) ={" "}
                  {(predResult.prob_occupied * 100).toFixed(1)}%
                </div>
              </div>
              <div className="flex gap-2">
                {predResult.count_probabilities.map((cp: any) => (
                  <Badge key={cp.people} variant="neutral">
                    {cp.people}p: {(cp.probability * 100).toFixed(0)}%
                  </Badge>
                ))}
              </div>
            </div>
          )}
        </GlassCard>
      </div>

      {/* Time-Series & Analytics Charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <GlassCard className="lg:col-span-7">
          <h3 className="text-base font-bold text-[var(--text-primary)]">
            CO2 (ppm) & Occupancy Count Over Time
          </h3>
          <p className="text-xs text-[var(--text-muted)] mb-3">
            Sampled across {data.counts.total_records.toLocaleString()} chronological sensor readings
          </p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={data.charts.time_series}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="timestamp" hide />
                <YAxis yAxisId="left" stroke="#10b981" fontSize={11} />
                <YAxis yAxisId="right" orientation="right" stroke="#8b5cf6" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderRadius: "12px" }} />
                <Legend />
                <Area
                  yAxisId="left"
                  type="monotone"
                  dataKey="S5_CO2"
                  name="CO2 (ppm)"
                  stroke="#10b981"
                  fill="rgba(16,185,129,0.2)"
                />
                <Line
                  yAxisId="right"
                  type="monotone"
                  dataKey="occupancy_count"
                  name="People Count"
                  stroke="#8b5cf6"
                  dot={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        <GlassCard className="lg:col-span-5">
          <h3 className="text-base font-bold text-[var(--text-primary)]">
            Feature Importances (Random Forest)
          </h3>
          <p className="text-xs text-[var(--text-muted)] mb-3">
            Relative importance of engineered sensor features
          </p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.feature_importances} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                <YAxis dataKey="feature" type="category" stroke="#94a3b8" fontSize={11} width={95} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderRadius: "12px" }} />
                <Bar dataKey="importance" fill="#06b6d4" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>
      </div>

      {/* Hourly Trends + Distribution + Actual vs Predicted */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <GlassCard className="lg:col-span-6">
          <h3 className="text-base font-bold text-[var(--text-primary)]">
            Hourly Occupancy Rate & Temperature
          </h3>
          <div className="h-60 w-full mt-3">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.charts.hourly}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="hour" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderRadius: "12px" }} />
                <Bar dataKey="occupancy_pct" name="Occupied %" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        <GlassCard className="lg:col-span-6">
          <div className="flex items-center justify-between mb-3">
            <div>
              <h3 className="text-base font-bold text-[var(--text-primary)]">
                Time-Based Evaluation (Last {testPct}% Split)
              </h3>
              <p className="text-xs text-[var(--text-muted)]">
                Confusion Matrix + Actual vs Predicted Occupancy
              </p>
            </div>
            <label className="text-xs flex items-center gap-2">
              Tail %:
              <input
                type="range"
                min="5"
                max="50"
                step="5"
                value={testPct}
                onChange={(e) => handleTestPctChange(Number(e.target.value))}
              />
              <b>{testPct}%</b>
            </label>
          </div>

          <div className="grid grid-cols-2 gap-3 mb-3 text-center text-xs">
            <div className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-2.5">
              <div className="text-[var(--text-muted)]">True Empty / False Occ</div>
              <div className="text-base font-bold text-emerald-300">
                {cm[0][0]} / <span className="text-rose-300">{cm[0][1]}</span>
              </div>
            </div>
            <div className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-2.5">
              <div className="text-[var(--text-muted)]">False Empty / True Occ</div>
              <div className="text-base font-bold text-amber-300">
                {cm[1][0]} / <span className="text-emerald-300">{cm[1][1]}</span>
              </div>
            </div>
          </div>

          <div className="h-44 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.charts.evaluation_series}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="timestamp" hide />
                <YAxis stroke="#94a3b8" fontSize={11} domain={[0, 1]} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderRadius: "12px" }} />
                <Legend />
                <Line type="stepAfter" dataKey="actual_occupied" name="Actual" stroke="#10b981" dot={false} />
                <Line type="stepAfter" dataKey="predicted_occupied" name="Predicted" stroke="#f59e0b" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>
      </div>

      {/* Anomalies & Observations */}
      <GlassCard>
        <div className="flex items-center gap-2 mb-3">
          <BarChart2 className="h-4 w-4 text-amber-400" />
          <h3 className="text-base font-bold text-[var(--text-primary)]">
            Threshold Anomalies & Sensor Observations
          </h3>
        </div>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {(data.anomalies || []).map((a: any, i: number) => (
            <div
              key={i}
              className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-xs"
            >
              <div className="flex items-center justify-between">
                <span className="font-bold text-[var(--text-primary)]">{a.type}</span>
                <Badge variant="amber">{a.occurrences} rows ({a.percent_of_rows}%)</Badge>
              </div>
              <div className="mt-1 text-[var(--text-secondary)]">
                Peak: <b>{a.peak_value}</b> at {a.peak_timestamp} (Occupancy count: {a.occupancy_at_peak})
              </div>
            </div>
          ))}
        </div>
      </GlassCard>
    </div>
  );
}
