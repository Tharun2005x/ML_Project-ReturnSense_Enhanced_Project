import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity, ArrowDownRight, ArrowUpRight, BarChart3, Boxes, BrainCircuit,
  Check, CheckCircle2, ChevronDown, CircleHelp, Cloud, Database, Download,
  FileSpreadsheet, Gauge, History, LayoutDashboard, Menu, PackageCheck,
  RefreshCw, RotateCcw, Search, Server, Settings2, ShieldCheck, Sparkles,
  Target, TrendingUp, Upload, X, Zap
} from 'lucide-react';

const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';
const HISTORY_KEY = 'returnsense_history_v2';
const initial = {
  customer_age: 28, product_price: 49.99, discount_percent: 10, product_rating: 4.2,
  past_purchase_count: 5, past_return_rate: 0.15, delivery_delay_days: 1,
  session_length_minutes: 35, num_product_views: 8, device_type: 'mobile',
  product_category: 'electronics', shipping_method: 'standard',
  payment_method: 'credit_card', used_coupon: 0
};
const nav = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard, group: 'WORKSPACE' },
  { id: 'predict', label: 'Prediction studio', icon: Target, group: 'WORKSPACE' },
  { id: 'models', label: 'Model selection', icon: BrainCircuit, group: 'INTELLIGENCE' },
  { id: 'insights', label: 'Feature insights', icon: BarChart3, group: 'INTELLIGENCE' },
  { id: 'evaluation', label: 'Evaluation centre', icon: Gauge, group: 'INTELLIGENCE' },
  { id: 'batch', label: 'Batch & history', icon: FileSpreadsheet, group: 'OPERATIONS' }
];
const fmt = (n, digits = 1) => Number.isFinite(Number(n)) ? (Number(n) * 100).toFixed(digits) + '%' : '—';
const pretty = s => String(s || '').replaceAll('_', ' ').replace(/\b\w/g, c => c.toUpperCase());
const readHistory = () => { try { return JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]'); } catch { return []; } };

function Metric({ label, value, detail, icon: Icon, tone = 'violet' }) {
  return <article className={`metric-card tone-${tone}`}><div className="metric-top"><span>{label}</span><span className="metric-icon"><Icon size={17}/></span></div><strong>{value}</strong><small>{detail}</small></article>;
}
function SectionTitle({ eyebrow, title, description, action }) {
  return <div className="section-title"><div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{description}</p></div>{action}</div>;
}
function Empty({ title, text }) {
  return <div className="empty-state"><div className="empty-mark"><Activity size={24}/></div><b>{title}</b><p>{text}</p></div>;
}

export default function App() {
  const [page, setPage] = useState('overview');
  const [drawer, setDrawer] = useState(false);
  const [health, setHealth] = useState({ state: 'checking', model_loaded: false });
  const [summary, setSummary] = useState(null);
  const [models, setModels] = useState([]);
  const [importance, setImportance] = useState([]);
  const [history, setHistory] = useState(readHistory);
  const [form, setForm] = useState(initial);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [metric, setMetric] = useState('F1');
  const [query, setQuery] = useState('');
  const [batchRows, setBatchRows] = useState([]);
  const [batchBusy, setBatchBusy] = useState(false);
  const [batchMessage, setBatchMessage] = useState('');

  const refresh = useCallback(async () => {
    try {
      const [h, s, m, f] = await Promise.all([
        fetch(`${API}/health`).then(r => r.json()),
        fetch(`${API}/project-summary`).then(r => r.json()),
        fetch(`${API}/model-comparison`).then(r => r.json()),
        fetch(`${API}/feature-importance`).then(r => r.json())
      ]);
      setHealth({ state: 'online', ...h });
      setSummary(s);
      setModels(m.models || []);
      setImportance(f.features || []);
    } catch {
      setHealth({ state: 'offline', model_loaded: false });
    }
  }, []);
  useEffect(() => { refresh(); const t = setInterval(refresh, 20000); return () => clearInterval(t); }, [refresh]);
  useEffect(() => { localStorage.setItem(HISTORY_KEY, JSON.stringify(history)); }, [history]);

  const changePage = id => { setPage(id); setDrawer(false); };
  const runPrediction = async (values = form, save = true) => {
    const response = await fetch(`${API}/predict`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(values)
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Prediction request failed');
    if (save) {
      const entry = { id: Date.now() + Math.random(), created: new Date().toISOString(), input: values, ...data };
      setHistory(prev => [entry, ...prev].slice(0, 500));
      setResult(data);
    }
    return data;
  };
  const submit = async e => {
    e.preventDefault(); setBusy(true); setError(''); setResult(null);
    try { await runPrediction(); }
    catch (e) { setError(e.message || 'Could not connect to the API.'); }
    finally { setBusy(false); }
  };
  const update = e => setForm(prev => ({ ...prev, [e.target.name]: e.target.type === 'number' ? Number(e.target.value) : e.target.value }));
  const exportHistory = () => {
    const rows = history.map(h => ({ date: h.created, result: h.label, probability: h.return_probability, price: h.input.product_price, category: h.input.product_category }));
    downloadCsv(rows, 'returnsense-prediction-history.csv');
  };
  const filteredModels = useMemo(() => models.filter(m => String(m.Model).toLowerCase().includes(query.toLowerCase())).sort((a,b) => Number(b[metric] || 0) - Number(a[metric] || 0)), [models, metric, query]);
  const bestModel = [...models].sort((a,b) => Number(b.F1 || 0) - Number(a.F1 || 0))[0];
  const metrics = summary?.metrics || {};
  const historyReturns = history.filter(h => h.prediction === 1).length;
  const avgRisk = history.length ? history.reduce((a,h) => a + Number(h.return_probability || 0), 0) / history.length : 0;

  async function handleBatch(file) {
    if (!file) return;
    setBatchBusy(true); setBatchMessage('Reading CSV and preparing predictions…');
    try {
      const text = await file.text();
      const lines = text.trim().split(/\r?\n/);
      const headers = lines[0].split(',').map(x => x.trim().replace(/^"|"$/g, ''));
      const required = Object.keys(initial);
      const missing = required.filter(k => !headers.includes(k));
      if (missing.length) throw new Error(`Missing required columns: ${missing.join(', ')}`);
      const records = lines.slice(1, 101).filter(Boolean).map(line => {
        const vals = line.split(',').map(x => x.trim().replace(/^"|"$/g, ''));
        const row = {};
        required.forEach(k => { const v = vals[headers.indexOf(k)]; row[k] = typeof initial[k] === 'number' ? Number(v) : v; });
        return row;
      });
      const done = [];
      for (let i = 0; i < records.length; i++) {
        const pred = await runPrediction(records[i], false);
        done.push({ order: i + 1, ...records[i], prediction: pred.label, return_probability: pred.return_probability });
      }
      setBatchRows(done);
      setBatchMessage(`${done.length} predictions completed. Results are ready to export.`);
    } catch (e) { setBatchMessage(e.message); }
    finally { setBatchBusy(false); }
  }

  return <div className="app-shell">
    <aside className={`sidebar ${drawer ? 'drawer-open' : ''}`}>
      <div className="brand-lockup"><div className="brand-symbol"><Boxes size={22}/></div><div><b>return<span>sense</span></b><small>COMMERCE INTELLIGENCE</small></div><button className="mobile-close" onClick={() => setDrawer(false)}><X size={18}/></button></div>
      <div className="workspace-switch"><div className="workspace-avatar">RS</div><div><b>Retail operations</b><small>CA4 · ML workspace</small></div><ChevronDown size={15}/></div>
      {['WORKSPACE','INTELLIGENCE','OPERATIONS'].map(group => <div className="nav-group" key={group}><label>{group}</label>{nav.filter(n => n.group === group).map(item => { const Icon = item.icon; return <button key={item.id} className={`nav-item ${page === item.id ? 'active' : ''}`} onClick={() => changePage(item.id)}><Icon size={17}/><span>{item.label}</span>{item.id === 'models' && <em>{models.length || '—'}</em>}</button>; })}</div>)}
      <div className="sidebar-bottom"><div className="api-card"><div className="api-card-top"><span className={`status-dot ${health.model_loaded ? 'live' : ''}`}/><b>{health.model_loaded ? 'Inference API live' : health.state === 'offline' ? 'API unavailable' : 'Model not loaded'}</b></div><p>{health.model_loaded ? 'Saved pipeline is ready for requests.' : 'Start FastAPI and ensure the model artifact exists.'}</p><button onClick={refresh}><RefreshCw size={13}/> Refresh status</button></div><div className="user-chip"><div className="user-avatar">GT</div><div><b>Project workspace</b><small>Student · CSE305</small></div><Settings2 size={16}/></div></div>
    </aside>
    {drawer && <button className="drawer-scrim" aria-label="Close navigation" onClick={() => setDrawer(false)}/>}
    <main className="main-area">
      <header className="topbar"><button className="menu-toggle" onClick={() => setDrawer(true)}><Menu size={20}/></button><div className="breadcrumbs">Workspace <span>/</span> <b>{nav.find(n => n.id === page)?.label || 'Overview'}</b></div><div className="top-actions"><span className="live-pill"><i className={health.model_loaded ? 'is-live' : ''}/>{health.model_loaded ? 'MODEL CONNECTED' : 'MODEL DISCONNECTED'}</span><button className="icon-button" onClick={refresh} title="Refresh data"><RefreshCw size={17}/></button><div className="top-avatar">RS</div></div></header>
      <div className="page-content">
        {page === 'overview' && <Overview summary={summary} models={models} bestModel={bestModel} history={history} historyReturns={historyReturns} avgRisk={avgRisk} onNavigate={changePage} />}
        {page === 'predict' && <PredictionPage form={form} update={update} submit={submit} busy={busy} result={result} error={error} health={health} />}
        {page === 'models' && <ModelPage models={filteredModels} allModels={models} metric={metric} setMetric={setMetric} query={query} setQuery={setQuery} bestModel={bestModel} summary={summary} />}
        {page === 'insights' && <InsightsPage importance={importance} summary={summary} />}
        {page === 'evaluation' && <EvaluationPage summary={summary} models={models} bestModel={bestModel} />}
        {page === 'batch' && <BatchPage history={history} batchRows={batchRows} batchBusy={batchBusy} batchMessage={batchMessage} onFile={handleBatch} onExport={exportHistory} onClear={() => setHistory([])} />}
      </div>
      <footer className="app-footer"><span>RETURNSENSE / CSE305 MACHINE LEARNING FUNDAMENTALS</span><span>MODEL-DRIVEN OPERATIONS <b>·</b> BUILD 02.4</span></footer>
    </main>
  </div>;
}

function Overview({ summary, models, bestModel, history, historyReturns, avgRisk, onNavigate }) {
  const metrics = summary?.metrics || {};
  return <>
    <SectionTitle eyebrow="INTELLIGENCE OVERVIEW / 01" title="Return risk, in focus." description="A decision-support workspace for understanding order return patterns and exploring model behaviour."
      action={<button className="primary-button" onClick={() => onNavigate('predict')}><Zap size={16}/> Run a prediction <ArrowUpRight size={16}/></button>}/>
    <section className="hero-panel"><div className="hero-copy"><div className="hero-kicker"><Sparkles size={14}/> PREDICTIVE COMMERCE SYSTEM</div><h2>See the signals<br/><i>behind every return.</i></h2><p>Translate customer, product and fulfilment signals into a model-estimated return likelihood. Explore model comparisons, evaluation evidence and prediction history in one place.</p><div className="hero-buttons"><button className="light-button" onClick={() => onNavigate('predict')}>Open prediction studio <ArrowUpRight size={15}/></button><button className="text-button" onClick={() => onNavigate('models')}>Explore model lab <ArrowUpRight size={15}/></button></div></div><div className="hero-orbit"><div className="orbit-ring ring-one"/><div className="orbit-ring ring-two"/><div className="orbit-core"><BrainCircuit size={36}/><span>ML</span></div><div className="orbit-node node-a"><Target size={16}/></div><div className="orbit-node node-b"><Database size={16}/></div><div className="orbit-node node-c"><Activity size={16}/></div><div className="orbit-caption">SIGNAL → SCORE → ACTION</div></div><div className="hero-index">RS / 2026</div></section>
    <div className="metric-grid">
      <Metric label="Training records" value={(summary?.dataset?.training_records || 200000).toLocaleString()} detail="Labelled orders in source data" icon={Database} tone="blue"/>
      <Metric label="Models evaluated" value={models.length || '—'} detail="Validation comparison candidates" icon={BrainCircuit} tone="violet"/>
      <Metric label="Final test F1" value={metrics.f1 != null ? fmt(metrics.f1) : '—'} detail={summary?.final_model || 'Run training to populate'} icon={Target} tone="amber"/>
      <Metric label="Your predictions" value={history.length} detail={`${historyReturns} classified as return`} icon={Activity} tone="mint"/>
    </div>
    <div className="dashboard-grid">
      <section className="surface model-spotlight"><div className="surface-head"><div><span className="eyebrow">MODEL SELECTION</span><h3>Validation leaderboard</h3></div><button className="link-button" onClick={() => onNavigate('models')}>View all <ArrowUpRight size={14}/></button></div>
        {models.length ? <><div className="winner-row"><div className="winner-icon"><ShieldCheck size={21}/></div><div><small>TOP VALIDATION F1</small><b>{bestModel?.Model}</b></div><strong>{fmt(bestModel?.F1)}</strong></div>{models.slice().sort((a,b)=>Number(b.F1)-Number(a.F1)).slice(0,4).map((m,i)=><div className="mini-model" key={m.Model}><span className="rank">0{i+1}</span><span>{m.Model}</span><div className="mini-track"><i style={{width:`${Math.max(0,Number(m.F1)*100)}%`}}/></div><b>{fmt(m.F1)}</b></div>)}</> : <Empty title="Model results not loaded" text="Run the training workflow to publish model_comparison.csv and the saved model metadata."/>}
      </section>
      <section className="surface activity-surface"><div className="surface-head"><div><span className="eyebrow">LIVE WORKSPACE</span><h3>Operational snapshot</h3></div><span className="subtle-tag">LOCAL SESSION</span></div><div className="activity-number"><strong>{history.length}</strong><span>predictions made<br/>from this browser</span></div><div className="activity-line"><div><span>Return classifications</span><b>{historyReturns}</b></div><div><span>Average estimated return probability</span><b>{history.length ? fmt(avgRisk) : '—'}</b></div></div><button className="wide-quiet" onClick={() => onNavigate('batch')}>Open prediction history <ArrowUpRight size={15}/></button></section>
    </div>
    <div className="workflow-strip"><div><span className="eyebrow">PROJECT PIPELINE</span><h3>From raw order data to an informed estimate.</h3></div>{[['01','Dataset','200K labelled orders'],['02','Notebook','Clean · explore · train'],['03','Model pipeline','Preprocessing + estimator'],['04','FastAPI','Validated inference'],['05','React UI','Interactive decision view']].map(([n,t,d],i)=><div className="workflow-step" key={n}><span>{n}</span><b>{t}</b><small>{d}</small>{i<4&&<ArrowUpRight size={13}/>}</div>)}</div>
  </>;
}

function PredictionPage({ form, update, submit, busy, result, error, health }) {
  const numeric = [
    ['Customer age','customer_age','number',10,100,'years'],['Product price','product_price','number',0.01,100000,'currency'],
    ['Discount','discount_percent','number',0,100,'%'],['Product rating','product_rating','number',0,5,'/ 5'],
    ['Past purchases','past_purchase_count','number',0,10000,'orders'],['Past return rate','past_return_rate','number',0,1,'0–1'],
    ['Delivery delay','delivery_delay_days','number',-30,365,'days'],['Session length','session_length_minutes','number',0,10000,'minutes'],
    ['Product views','num_product_views','number',0,10000,'views']
  ];
  const selects = [['Device type','device_type',['mobile','desktop','tablet']],['Product category','product_category',['beauty','clothing','electronics','home','sports','toys']],['Shipping method','shipping_method',['standard','express','same_day']],['Payment method','payment_method',['paypal','credit_card','debit_card','apple_pay']]];
  return <>
    <SectionTitle eyebrow="INFERENCE WORKSPACE / 02" title="Prediction studio" description="Create a single-order inference request using the same 14 input features used by the fitted preprocessing and model pipeline." action={<span className={`connection-tag ${health.model_loaded ? 'connected' : ''}`}><span/>{health.model_loaded ? 'Pipeline ready' : 'Waiting for API'}</span>}/>
    <div className="prediction-layout"><form className="surface prediction-form" onSubmit={submit}>
      <div className="form-section-head"><div className="number-chip">01</div><div><h3>Order & customer signals</h3><p>Numeric attributes captured at order level.</p></div></div>
      <div className="input-grid">{numeric.map(([label,name,type,min,max,hint])=><label className="input-field" key={name}><span>{label}<small>{hint}</small></span><input name={name} type={type} min={min} max={max} step="any" value={form[name]} onChange={update} required/></label>)}</div>
      <div className="form-divider"/>
      <div className="form-section-head"><div className="number-chip">02</div><div><h3>Commerce context</h3><p>Categorical signals are encoded by the saved pipeline.</p></div></div>
      <div className="input-grid">{selects.map(([label,name,opts])=><label className="input-field" key={name}><span>{label}</span><select name={name} value={form[name]} onChange={update}>{opts.map(o=><option key={o} value={o}>{pretty(o)}</option>)}</select></label>)}<label className="input-field"><span>Coupon used</span><select name="used_coupon" value={form.used_coupon} onChange={update}><option value={0}>No coupon</option><option value={1}>Coupon applied</option></select></label></div>
      <div className="form-actions"><span><ShieldCheck size={15}/> Input validation is enforced by FastAPI.</span><button className="primary-button" disabled={busy || !health.model_loaded}>{busy ? <><RefreshCw className="spin" size={16}/> Scoring order…</> : <>Generate risk estimate <ArrowUpRight size={16}/></>}</button></div>
      {error && <div className="error-banner"><CircleHelp size={17}/>{error}</div>}
    </form>
    <aside className="surface result-card"><div className="surface-head"><div><span className="eyebrow">INFERENCE OUTPUT</span><h3>Risk assessment</h3></div><span className="subtle-tag">LIVE MODEL</span></div>{result ? <><div className={`result-status ${result.prediction === 1 ? 'high' : 'low'}`}><div>{result.prediction === 1 ? <RotateCcw size={23}/> : <PackageCheck size={23}/>}</div><span>{result.prediction === 1 ? 'RETURN SIGNAL' : 'NON-RETURN SIGNAL'}</span><h2>{result.label}</h2><p>{result.message}</p></div><div className="probability-block"><div><span>Estimated return probability</span><b>{fmt(result.return_probability)}</b></div><div className="probability-track"><i style={{width:`${result.return_probability*100}%`}}/></div><div className="probability-foot"><span>0% · lower estimate</span><span>100% · higher estimate</span></div></div><div className="confidence-row"><span>Prediction confidence</span><b>{result.confidence_percent}%</b></div><div className="result-disclaimer">This score is a model estimate, not a guarantee or a reason to restrict customer return rights.</div></> : <Empty title="No inference generated yet" text="Complete the order profile and run the model. The live response and estimated probability will appear here."/>}</aside></div>
  </>;
}

function ModelPage({ models, allModels, metric, setMetric, query, setQuery, bestModel, summary }) {
  const options = ['F1','Accuracy','Precision','Recall','ROC_AUC','PR_AUC'];
  return <>
    <SectionTitle eyebrow="EXPERIMENT TRACKER / 03" title="Model selection lab" description="Compare independent classifiers and ensemble candidates on validation data. The selected production pipeline is loaded separately by the inference API." action={<span className="subtle-tag">{allModels.length} CANDIDATES</span>}/>
    <div className="model-lab-banner"><div className="lab-icon"><BrainCircuit size={24}/></div><div><span className="eyebrow">SELECTION POLICY</span><h3>Evidence before deployment.</h3><p>Models are ranked on validation performance. Test data is reserved for the final, one-time evaluation.</p></div><div className="selection-rule"><small>PRIMARY RANKING METRIC</small><b>Validation F1</b><span>Balances precision and recall</span></div></div>
    <div className="model-toolbar"><div className="search-box"><Search size={16}/><input placeholder="Search algorithms…" value={query} onChange={e=>setQuery(e.target.value)}/></div><label className="sort-select">Rank by <select value={metric} onChange={e=>setMetric(e.target.value)}>{options.map(o=><option key={o} value={o}>{o.replace('_','-')}</option>)}</select></label></div>
    {!allModels.length ? <div className="surface"><Empty title="No experiment results available" text="Run python train_model.py. The training workflow exports documentation/model_comparison.csv, which this page reads from the API."/><div className="code-hint">python train_model.py</div></div> : <>
      <div className="model-card-grid">{models.map((m,i)=><article className={`model-card ${m.Model === bestModel?.Model ? 'is-best' : ''}`} key={m.Model}><div className="model-card-top"><span className="model-rank">#{i+1}</span>{m.Model === bestModel?.Model && <span className="winner-label"><Check size={12}/> TOP F1</span>}</div><h3>{m.Model}</h3><div className="model-primary-score"><strong>{fmt(m[metric])}</strong><span>{metric.replace('_','-')}</span></div><div className="score-bars">{[['Accuracy',m.Accuracy],['Precision',m.Precision],['Recall',m.Recall],['F1',m.F1]].map(([k,v])=><div className="score-row" key={k}><span>{k}</span><div><i style={{width:`${Math.max(0,Number(v)*100)}%`}}/></div><b>{fmt(v)}</b></div>)}</div><div className="model-secondary"><span>ROC-AUC <b>{fmt(m.ROC_AUC)}</b></span><span>PR-AUC <b>{fmt(m.PR_AUC)}</b></span></div></article>)}</div>
      <div className="surface comparison-table"><div className="surface-head"><div><span className="eyebrow">FULL EXPERIMENT MATRIX</span><h3>Validation scorecard</h3></div><span className="subtle-tag">SORTED BY {metric}</span></div><div className="table-scroll"><table><thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th><th>PR-AUC</th></tr></thead><tbody>{models.map(m=><tr key={m.Model}><td>{m.Model}</td>{['Accuracy','Precision','Recall','F1','ROC_AUC','PR_AUC'].map(k=><td key={k}>{fmt(m[k])}</td>)}</tr>)}</tbody></table></div></div>
    </>}
    <div className="selection-note"><ShieldCheck size={18}/><p><b>Deployed model:</b> {summary?.final_model || 'Not yet trained'}. This is the fitted model stored in <code>models/model_pipeline.joblib</code>. The comparison cards are validation results; they do not switch the live model automatically.</p></div>
  </>;
}

function InsightsPage({ importance, summary }) {
  const max = Math.max(...importance.map(x=>Number(x.importance_mean)||0), 0.00001);
  return <>
    <SectionTitle eyebrow="MODEL INTERPRETATION / 04" title="What moves the score?" description="Permutation importance estimates how much validation performance changes when one feature is shuffled. It indicates model reliance, not causation."/>
    <div className="insights-grid"><section className="surface importance-panel"><div className="surface-head"><div><span className="eyebrow">PERMUTATION IMPORTANCE</span><h3>Feature influence ranking</h3></div><span className="subtle-tag">VALIDATION SAMPLE</span></div>{importance.length ? <div className="importance-list">{importance.map((f,i)=><div className="importance-row" key={f.feature}><span className="importance-rank">{String(i+1).padStart(2,'0')}</span><div className="importance-name"><b>{pretty(f.feature)}</b><div><i style={{width:`${Math.max(2,Number(f.importance_mean)/max*100)}%`}}/></div></div><strong>{Number(f.importance_mean).toFixed(4)}</strong></div>)}</div> : <Empty title="Importance data not found" text="Run the model training workflow to export permutation_importance.csv."/>}</section>
      <aside className="surface interpretation-card"><div className="insight-orb"><Sparkles size={27}/></div><span className="eyebrow">HOW TO READ THIS</span><h3>Importance is not causality.</h3><p>If shuffling a feature reduces validation F1, the fitted model relied on that feature for its predictions.</p><ul><li>Higher score = stronger measured reliance.</li><li>Correlated features can share or mask importance.</li><li>Importance does not prove a feature causes returns.</li></ul><div className="final-model-chip"><span>Analysed model</span><b>{summary?.final_model || 'Not trained'}</b></div></aside></div>
  </>;
}

function EvaluationPage({ summary, models, bestModel }) {
  const m = summary?.metrics || {}, cm = summary?.confusion_matrix || {}, cv = summary?.cross_validation || {};
  const vals = [['Accuracy',m.accuracy],['Precision',m.precision],['Recall',m.recall],['F1 score',m.f1],['ROC-AUC',m.roc_auc],['PR-AUC',m.pr_auc]];
  return <>
    <SectionTitle eyebrow="VALIDATION & GENERALISATION / 05" title="Evaluation centre" description="Review the selected pipeline's untouched test results, training-only cross-validation and classification error profile."/>
    <div className="evaluation-banner"><div><span className="eyebrow">FINAL TEST EVALUATION</span><h3>{summary?.final_model || 'Model not trained'}</h3><p>Evaluated once on a held-out test partition after validation-based selection.</p></div><div className="test-badge"><b>{(summary?.dataset?.test_records || 0).toLocaleString()}</b><span>TEST RECORDS</span></div></div>
    <div className="evaluation-metrics">{vals.map(([k,v])=><div className="evaluation-metric" key={k}><span>{k}</span><b>{v == null ? '—' : fmt(v)}</b><div><i style={{width:`${Math.max(0,Number(v||0)*100)}%`}}/></div></div>)}</div>
    <div className="evaluation-grid"><section className="surface"><div className="surface-head"><div><span className="eyebrow">CLASSIFICATION ERRORS</span><h3>Confusion matrix</h3></div><span className="subtle-tag">ACTUAL VS PREDICTED</span></div>{Object.keys(cm).length ? <div className="confusion-grid"><div/><div className="cm-axis">PREDICTED 0</div><div className="cm-axis">PREDICTED 1</div><div className="cm-axis vertical">ACTUAL 0</div><div className="cm-cell correct"><small>TRUE NEGATIVE</small><b>{cm.true_negative}</b></div><div className="cm-cell error"><small>FALSE POSITIVE</small><b>{cm.false_positive}</b></div><div className="cm-axis vertical">ACTUAL 1</div><div className="cm-cell error"><small>FALSE NEGATIVE</small><b>{cm.false_negative}</b></div><div className="cm-cell correct"><small>TRUE POSITIVE</small><b>{cm.true_positive}</b></div></div> : <Empty title="Confusion matrix unavailable" text="Run training to store test confusion-matrix counts in model_metadata.json."/>}</section>
      <section className="surface"><div className="surface-head"><div><span className="eyebrow">STABILITY CHECK</span><h3>Cross-validation</h3></div><span className="subtle-tag">TRAINING DATA ONLY</span></div>{Object.keys(cv).length ? <div className="cv-list">{Object.entries(cv).map(([k,v])=><div key={k}><span>{pretty(k)}</span><b>{fmt(v)}</b></div>)}</div> : <Empty title="CV results unavailable" text="Cross-validation results will appear after the training script saves metadata."/>}<div className="cv-footnote">Stratified 3-fold CV. Compare these values with held-out test metrics to discuss generalisation.</div></section></div>
    <div className="selection-note"><ShieldCheck size={18}/><p><b>Evaluation discipline:</b> Never use test-set results to choose a model or tune hyperparameters. Model comparison and tuning use training/validation data only.</p></div>
  </>;
}

function BatchPage({ history, batchRows, batchBusy, batchMessage, onFile, onExport, onClear }) {
  return <>
    <SectionTitle eyebrow="OPERATIONS / 06" title="Batch scoring & history" description="Score a CSV containing the 14 model input columns, review completed batches and export browser-session prediction history." action={<button className="quiet-button" onClick={onExport}><Download size={15}/> Export history</button>}/>
    <section className="surface upload-panel"><div className="upload-symbol"><Upload size={23}/></div><div className="upload-copy"><h3>Import an order batch</h3><p>Upload a CSV with the 14 input feature headers. Up to 100 rows are processed per upload.</p><small>Expected fields: customer_age, product_price, discount_percent, product_rating and the remaining model features.</small></div><label className="upload-button">{batchBusy ? 'Processing…' : 'Choose CSV file'}<input type="file" accept=".csv,text/csv" disabled={batchBusy} onChange={e=>onFile(e.target.files?.[0])}/></label></section>
    {batchMessage && <div className="batch-message"><Activity size={16}/>{batchMessage}</div>}
    {batchRows.length > 0 && <section className="surface comparison-table"><div className="surface-head"><div><span className="eyebrow">LATEST BATCH</span><h3>{batchRows.length} scored rows</h3></div><button className="link-button" onClick={()=>downloadCsv(batchRows,'returnsense-batch-results.csv')}><Download size={14}/> Download results</button></div><BatchTable rows={batchRows}/></section>}
    <section className="surface comparison-table history-panel"><div className="surface-head"><div><span className="eyebrow">LOCAL PREDICTION LOG</span><h3>Recent predictions</h3></div><div className="history-actions"><span className="subtle-tag">{history.length} RECORDS</span><button className="link-button danger-link" onClick={onClear}>Clear history</button></div></div>{history.length ? <div className="table-scroll"><table><thead><tr><th>Timestamp</th><th>Category</th><th>Price</th><th>Prediction</th><th>Return probability</th></tr></thead><tbody>{history.slice(0,30).map(h=><tr key={h.id}><td>{new Date(h.created).toLocaleString()}</td><td>{pretty(h.input.product_category)}</td><td>{Number(h.input.product_price).toFixed(2)}</td><td><span className={`table-status ${h.prediction===1?'returned':'not-returned'}`}>{h.label}</span></td><td>{fmt(h.return_probability)}</td></tr>)}</tbody></table></div> : <Empty title="No saved predictions" text="Predictions made from this browser will appear here. History is stored locally, not in a shared database."/>}</section>
    <div className="selection-note"><ShieldCheck size={18}/><p><b>CSV note:</b> The uploader expects a simple comma-separated file with column names matching the API schema. The batch parser is intended for straightforward CSV values; quoted fields containing commas are not supported.</p></div>
  </>;
}
function BatchTable({ rows }) { return <div className="table-scroll"><table><thead><tr><th>Row</th><th>Category</th><th>Price</th><th>Prediction</th><th>Probability</th></tr></thead><tbody>{rows.map(r=><tr key={r.order}><td>{r.order}</td><td>{pretty(r.product_category)}</td><td>{Number(r.product_price).toFixed(2)}</td><td>{r.prediction}</td><td>{fmt(r.return_probability)}</td></tr>)}</tbody></table></div>; }
function downloadCsv(rows, name) {
  if (!rows.length) return;
  const headers = Object.keys(rows[0]);
  const csv = [headers.join(','), ...rows.map(r => headers.map(h => `"${String(r[h] ?? '').replaceAll('"','""')}"`).join(','))].join('\n');
  const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8;' }));
  const a = document.createElement('a'); a.href = url; a.download = name; a.click(); URL.revokeObjectURL(url);
}
