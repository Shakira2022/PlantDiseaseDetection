import { ChangeEvent, DragEvent, useEffect, useMemo, useState } from 'react'
import { classifications } from './classifications'

type Prediction = {
  label: string
  crop: string
  condition: string
  confidence: number
  is_healthy: boolean
}

type ApiResponse = {
  model: string
  crop_scope?: string | null
  prediction: Prediction
  top_predictions: Prediction[]
}

type ClassOption = { label: string; crop: string; condition: string }
type EpochMetrics = { epoch: number; train_loss: number; train_accuracy: number; validation_loss: number; validation_accuracy: number; validation_macro_f1: number; validation_confidence: number; external_validation_loss: number | null; external_validation_accuracy: number | null; external_validation_macro_f1: number | null; external_validation_confidence: number | null }
type TrainingStatus = {
  phase: string
  percent: number
  message: string
  resume?: boolean
  dataset?: 'feedback' | 'plantdoc'
  api_version?: number
  plantdoc_split_counts?: Record<string, number>
  source_images?: number
  base_train_images?: number
  plantdoc_train_images?: number
  plantdoc_test_images?: number
  plantdoc_classes?: number
  plantdoc_ingested_images?: number
  feedback_ingested_images?: number
  external_metrics?: { accuracy: number; macro_f1: number; loss?: number; mean_confidence?: number; images: number; classes: number } | null
  feedback_images?: number
  train_images?: number
  validation_images?: number
  test_images?: number
  epoch?: number
  epochs?: number
  batch?: number
  batches?: number
  checkpoint?: string | null
  can_resume?: boolean
  checkpoint_epoch?: number
  checkpoint_dataset?: 'feedback' | 'plantdoc'
  checkpoint_path?: string | null
  checkpoint_epochs?: number[]
  validation_accuracy?: number
  validation_loss?: number
  validation_confidence?: number
  external_validation_images?: number
  external_validation_metrics?: { loss: number; accuracy: number; macro_f1: number; mean_confidence: number; images: number } | null
  current_loss?: number
  train_loss?: number
  train_accuracy?: number
  metrics_history?: EpochMetrics[]
  test_metrics?: { test_accuracy: number; test_macro_f1: number; test_loss?: number; mean_confidence?: number; images?: number }
  feedback_metrics?: { fit_accuracy: number; correct: number; total: number }
  error?: string
}

const API_URL = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'
const imageTypes = new Set(['image/jpeg', 'image/png', 'image/webp', 'image/bmp'])

export default function App() {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [result, setResult] = useState<ApiResponse | null>(null)
  const [cropSelection, setCropSelection] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [apiReady, setApiReady] = useState<boolean | null>(null)
  const [showClasses, setShowClasses] = useState(false)
  const [showCropPicker, setShowCropPicker] = useState(false)
  const [feedbackClasses, setFeedbackClasses] = useState<ClassOption[]>([])
  const [showTraining, setShowTraining] = useState(false)
  const [trainingStatus, setTrainingStatus] = useState<TrainingStatus>({ phase: 'idle', percent: 0, message: 'Choose a dataset to begin fine-tuning.' })

  useEffect(() => {
    fetch(`${API_URL}/api/health`).then((response) => setApiReady(response.ok)).catch(() => setApiReady(false))
  }, [])

  useEffect(() => {
    if (!apiReady) return
    fetch(`${API_URL}/api/classes`)
      .then(async (response) => response.ok ? response.json() : [])
      .then((payload) => setFeedbackClasses(Array.isArray(payload) ? payload : []))
      .catch(() => setFeedbackClasses([]))
  }, [apiReady])

  useEffect(() => {
    if (!apiReady) return
    let active = true
    const refresh = () => fetch(`${API_URL}/api/training/status`).then((response) => response.json()).then((status) => { if (active) setTrainingStatus(status) }).catch(() => undefined)
    refresh()
    const timer = window.setInterval(() => {
      if (showTraining || ['starting', 'training', 'validating', 'evaluating_test', 'checking_feedback', 'checking_plantdoc', 'stopping'].includes(trainingStatus.phase)) refresh()
    }, 1000)
    return () => { active = false; window.clearInterval(timer) }
  }, [apiReady, showTraining, trainingStatus.phase])

  useEffect(() => {
    if (!file) { setPreview(null); return }
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  useEffect(() => {
    const closeOnEscape = (event: KeyboardEvent) => { if (event.key === 'Escape') { setShowClasses(false); setShowCropPicker(false) } }
    window.addEventListener('keydown', closeOnEscape)
    return () => window.removeEventListener('keydown', closeOnEscape)
  }, [])

  const statusCopy = useMemo(() => {
    if (apiReady === null) return 'Checking model service…'
    return apiReady ? 'Color ResNet-18 model ready' : 'Model service is offline'
  }, [apiReady])
  const availableCrops = useMemo(() => [...new Set(feedbackClasses.map((item) => item.crop))].sort(), [feedbackClasses])

  function chooseFile(nextFile?: File) {
    setError(null); setResult(null); setCropSelection('')
    if (!nextFile) return
    if (!imageTypes.has(nextFile.type)) {
      setError('Choose a JPEG, PNG, WebP, or BMP image.'); return
    }
    if (nextFile.size > 10 * 1024 * 1024) {
      setError('Choose an image smaller than 10 MB.'); return
    }
    setFile(nextFile)
  }

  function onInput(event: ChangeEvent<HTMLInputElement>) { chooseFile(event.target.files?.[0]) }
  function onDrop(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault(); setDragging(false); chooseFile(event.dataTransfer.files[0])
  }

  async function classify() {
    if (!file) { setError('Upload a plant-leaf image first.'); return }
    setLoading(true); setError(null); setResult(null)
    try {
      const body = new FormData(); body.append('image', file); if (cropSelection) body.append('crop', cropSelection)
      const response = await fetch(`${API_URL}/api/predict`, { method: 'POST', body })
      const payload = await response.json()
      if (!response.ok) throw new Error(payload.detail ?? 'The image could not be classified.')
      setResult(payload as ApiResponse)
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'The image could not be classified.')
    } finally { setLoading(false) }
  }

  function reset() { setFile(null); setResult(null); setError(null); setCropSelection('') }

  return (
    <main className="leaf-pattern min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-emerald-950/10 bg-white/75 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-5 py-4">
          <div className="flex items-center gap-3">
            <div className="grid h-10 w-10 place-items-center rounded-xl bg-emerald-700 text-xl text-white">⌁</div>
            <div><h1 className="text-lg font-bold tracking-tight text-emerald-950">LeafLens</h1><p className="text-xs text-slate-500">Plant condition classifier</p></div>
          </div>
          <div className="flex items-center gap-2">
            <button onClick={() => setShowTraining(true)} disabled={!apiReady} className="rounded-lg bg-emerald-700 px-3 py-2 text-xs font-bold text-white transition hover:bg-emerald-800 disabled:opacity-50">Train model</button>
            <div className={`rounded-full px-3 py-1 text-xs font-semibold ${apiReady ? 'bg-emerald-100 text-emerald-800' : 'bg-amber-100 text-amber-800'}`}>
              <span className="mr-1.5 inline-block h-1.5 w-1.5 rounded-full bg-current" />{statusCopy}
            </div>
          </div>
        </div>
      </header>

      {showTraining ? <TrainingPage status={trainingStatus} onBack={() => setShowTraining(false)} onStarted={() => setTrainingStatus((current) => ({ ...current, phase: 'starting', percent: 0, message: 'Starting selected-dataset fine-tuning.' }))} /> : <section className="mx-auto max-w-6xl px-5 pb-12 pt-14">
        <div className="max-w-3xl">
          <h2 className="text-4xl font-black tracking-tight text-emerald-950 sm:text-5xl">Check a leaf image for a predicted plant condition.</h2>
          <p className="mt-5 text-lg leading-8 text-slate-600">Upload a clear color photo. You can optionally choose its crop to limit the Color ResNet-18 prediction to that crop’s supported conditions, or skip crop selection to classify across all <button onClick={() => setShowClasses(true)} className="browse-class-button mx-1 inline-flex align-middle"><span>38 classes</span></button>.</p>
        </div>

        <div className="mt-10 grid gap-7 lg:grid-cols-[1fr_.9fr]">
          <section className="rounded-3xl border border-emerald-950/10 bg-white p-6 shadow-soft sm:p-8">
            <div className="mb-5 flex items-center justify-between"><h3 className="text-xl font-bold">1. Upload a leaf image</h3>{file && <button onClick={reset} className="text-sm font-semibold text-emerald-700 hover:text-emerald-900">Start again</button>}</div>
            <label onDragEnter={() => setDragging(true)} onDragLeave={() => setDragging(false)} onDragOver={(e) => e.preventDefault()} onDrop={onDrop}
              className={`group flex min-h-80 cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-5 text-center transition ${dragging ? 'border-emerald-600 bg-emerald-50' : 'border-emerald-200 bg-emerald-50/40 hover:border-emerald-500 hover:bg-emerald-50'}`}>
              <input type="file" accept="image/jpeg,image/png,image/webp,image/bmp" onChange={onInput} className="sr-only" />
              {preview ? <img src={preview} alt="Selected leaf" className="max-h-72 rounded-xl object-contain shadow-md" /> : <><span className="text-5xl">🌿</span><strong className="mt-4 text-lg">Drop an image here</strong><span className="mt-2 text-sm text-slate-500">or select a JPEG, PNG, WebP, or BMP (max 10 MB)</span></>}
            </label>
            {file && <p className="mt-3 truncate text-sm text-slate-500">Selected: {file.name}</p>}
            {file && <div className="mt-5 rounded-xl bg-slate-50 p-4"><div className="flex flex-wrap items-center justify-between gap-3"><div><p className="text-sm font-bold text-slate-700">Crop selection <span className="font-normal text-slate-500">(optional)</span></p><p className="mt-1 text-xs text-slate-500">{cropSelection ? `Prediction limited to ${cropSelection}.` : 'Skip to classify across all supported crops.'}</p></div><button type="button" onClick={() => setShowCropPicker(true)} className="rounded-lg border border-emerald-700 px-3 py-2 text-sm font-bold text-emerald-800 hover:bg-emerald-50">{cropSelection ? 'Change crop' : 'Choose crop'}</button></div>{cropSelection && <button type="button" onClick={() => { setCropSelection(''); setResult(null) }} className="mt-3 text-xs font-semibold text-slate-500 underline hover:text-slate-800">Remove crop selection</button>}</div>}
            {error && <p role="alert" className="mt-4 rounded-xl bg-rose-50 p-3 text-sm font-medium text-rose-700">{error}</p>}
            <button disabled={loading || !file || !apiReady} onClick={classify} className="mt-6 w-full rounded-xl bg-emerald-700 px-5 py-3.5 font-bold text-white transition hover:bg-emerald-800 disabled:cursor-not-allowed disabled:bg-slate-300">
              {loading ? 'Analysing leaf image…' : 'Classify image'}
            </button>
          </section>

          <section aria-live="polite" className="rounded-3xl border border-emerald-950/10 bg-emerald-950 p-6 text-white shadow-soft sm:p-8">
            <p className="text-sm font-bold uppercase tracking-[.16em] text-emerald-300">2. Prediction</p>
            {!result ? <div className="grid min-h-80 place-items-center text-center"><div><span className="text-5xl">🔎</span><p className="mt-4 text-lg font-semibold">Your prediction will appear here.</p><p className="mt-2 max-w-sm text-sm leading-6 text-emerald-100/70">Use a well lit, close image of one leaf for the best match.</p></div></div> : <><ResultPanel result={result} /><FeedbackPanel key={`${file?.name}-${file?.lastModified}-${result.prediction.label}`} result={result} file={file} classes={feedbackClasses} /></>}
          </section>
        </div>

      </section>}
      {showClasses && <ClassificationsModal onClose={() => setShowClasses(false)} />}
      {showCropPicker && <CropPickerModal crops={availableCrops} selectedCrop={cropSelection} onSelect={(crop) => { setCropSelection(crop); setResult(null); setError(null); setShowCropPicker(false) }} onSkip={() => { setCropSelection(''); setResult(null); setShowCropPicker(false) }} onClose={() => setShowCropPicker(false)} />}
    </main>
  )
}

function TrainingPage({ status: receivedStatus, onBack, onStarted }: { status: TrainingStatus; onBack: () => void; onStarted: () => void }) {
  const [epochs, setEpochs] = useState(() => {
    const saved = Number(window.localStorage.getItem('leaflens.trainingEpochs'))
    return [1, 2, 3, 4, 5, 8, 10].includes(saved) ? saved : 3
  })
  const [dataset, setDataset] = useState<'feedback' | 'plantdoc'>('feedback')
  const [showLearning, setShowLearning] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [showStopConfirm, setShowStopConfirm] = useState(false)
  const recordedDataset = receivedStatus.dataset ?? (receivedStatus.phase !== 'idle'
    ? (receivedStatus.feedback_metrics ? 'feedback' : receivedStatus.external_metrics ? 'plantdoc' : receivedStatus.checkpoint_dataset)
    : undefined)
  const differentDatasetRun = Boolean(recordedDataset && recordedDataset !== dataset)
  const status: TrainingStatus = differentDatasetRun ? {
    ...receivedStatus, dataset, phase: 'idle', percent: 0,
    message: `No ${dataset === 'plantdoc' ? 'PlantDoc' : 'feedback'} training run yet.`,
    metrics_history: [], checkpoint_epochs: [], test_metrics: undefined,
    external_metrics: undefined, feedback_metrics: undefined,
    validation_accuracy: undefined, validation_loss: undefined,
    validation_confidence: undefined, external_validation_metrics: undefined,
    checkpoint_path: receivedStatus.checkpoint_dataset === dataset ? receivedStatus.checkpoint_path : null,
    checkpoint_epoch: receivedStatus.checkpoint_dataset === dataset ? receivedStatus.checkpoint_epoch : undefined,
    can_resume: receivedStatus.checkpoint_dataset === dataset && receivedStatus.can_resume,
  } : receivedStatus
  const running = ['starting', 'training', 'validating', 'evaluating_test', 'checking_feedback', 'checking_plantdoc', 'stopping'].includes(status.phase)
  const backendUpdated = status.api_version === 2
  const selectedImages = dataset === 'plantdoc' ? (backendUpdated ? (status.plantdoc_train_images ?? 0) : 0) : (status.feedback_images ?? 0)
  const canContinue = status.can_resume && status.checkpoint_dataset === dataset && ['stopped', 'interrupted', 'failed'].includes(status.phase)
  async function startTraining(resume = false) {
    setBusy(true); setError('')
    try {
      const completedEpoch = resume ? (status.checkpoint_epoch ?? 0) : 0
      const epochsToRun = resume ? epochs - completedEpoch : epochs
      if (epochsToRun < 1) throw new Error(`The saved checkpoint is already at epoch ${completedEpoch}. Choose a higher total target epoch before continuing.`)
      const response = await fetch(`${API_URL}/api/training/start`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ epochs: epochsToRun, dataset, resume }) })
      const payload = await response.json()
      if (!response.ok) throw new Error(payload.detail ?? 'Could not start training.')
      onStarted()
    } catch (caught) { setError(caught instanceof Error ? caught.message : 'Could not start training.') }
    finally { setBusy(false) }
  }
  async function stopTraining() {
    setBusy(true); setError('')
    try {
      const response = await fetch(`${API_URL}/api/training/stop`, { method: 'POST' })
      const payload = await response.json().catch(() => ({}))
      if (response.status === 404) throw new Error('The running Python API does not have the stop endpoint yet. Stop and restart it from app/api with python main.py, then reload the page.')
      if (!response.ok) throw new Error(payload.detail ?? 'Could not stop training.')
      setShowStopConfirm(false)
    } catch (caught) { setError(caught instanceof Error ? caught.message : 'Could not stop training.') }
    finally { setBusy(false) }
  }
  return <section className="mx-auto max-w-5xl px-5 py-10 text-slate-900">
    <button onClick={onBack} className="mb-5 rounded-lg px-3 py-2 text-sm font-bold text-emerald-800 transition hover:bg-emerald-100">← Back to classifier</button>
    <div className="overflow-hidden rounded-3xl bg-white shadow-soft">
      <header className="px-6 py-5 sm:px-8"><p className="text-xs font-bold uppercase tracking-[.17em] text-emerald-700">Dataset training</p><h3 id="training-heading" className="mt-1 text-2xl font-black text-emerald-950">Fine-tune the model</h3><p className="mt-1 text-sm text-slate-600">Continue from the latest saved ResNet-18 checkpoint using a selected labeled dataset.</p></header>
      <div className="space-y-5 p-6 sm:p-8">
        <div><label htmlFor="training-dataset" className="text-sm font-bold text-slate-800">Choose dataset</label><select id="training-dataset" value={dataset} disabled={running} onChange={(event) => setDataset(event.target.value as 'feedback' | 'plantdoc')} className="ml-3 rounded-lg bg-slate-100 px-3 py-2 text-sm outline-none focus:ring-2 focus:ring-emerald-500"><option value="feedback">Confirmed user feedback</option><option value="plantdoc">PlantDoc field dataset</option></select></div>
        {dataset === 'plantdoc' && !backendUpdated && <p role="status" className="rounded-xl bg-amber-50 p-3 text-sm text-amber-900">The Python backend is running older code, so PlantDoc counts are hidden to avoid showing a false zero. Restart it with <code>python main.py</code> from <code>app/api</code>.</p>}
        <div className="grid gap-3 sm:grid-cols-4"><StatCard label="Selected training images" value={dataset === 'plantdoc' && !backendUpdated ? '—' : selectedImages.toLocaleString()} /><StatCard label="Already ingested" value={(dataset === 'plantdoc' ? status.plantdoc_ingested_images : status.feedback_ingested_images ?? 0)?.toLocaleString() ?? '0'} /><StatCard label="Combined training images" value={dataset === 'plantdoc' && !backendUpdated ? '—' : ((status.base_train_images ?? 0) + selectedImages).toLocaleString()} /><StatCard label="Original validation images" value={(status.validation_images ?? 0).toLocaleString()} /></div>
        {dataset === 'plantdoc' && backendUpdated && <div className="grid gap-3 sm:grid-cols-4"><StatCard label="PlantDoc validation images" value={(status.plantdoc_split_counts?.validation ?? 0).toLocaleString()} /><StatCard label="PlantDoc test images" value={(status.plantdoc_split_counts?.test ?? 0).toLocaleString()} /><StatCard label="PlantDoc classes available" value={(status.plantdoc_classes ?? 0).toLocaleString()} /><StatCard label="PlantDoc images in train split" value={(status.plantdoc_ingested_images ?? 0).toLocaleString()} /></div>}
        <div className="rounded-2xl bg-emerald-50 p-4 text-sm leading-6 text-emerald-950">{dataset === 'plantdoc' ? 'PlantDoc train images are moved into the matching class folders in the project training split only after a full epoch passes validation and its checkpoint is saved. If PlantDoc has a validation folder, it is evaluated alongside the original validation split; if not, validation uses the original split. The original held-out test split and PlantDoc test split are evaluated separately at the end; test images are never moved into training.' : 'Confirmed feedback images are moved into their matching project training class folders after the first validated checkpoint, so they cannot be selected for training repeatedly.'} Validation selects the best checkpoint; held-out test data is used only for final evaluation.</div>
        <div><label htmlFor="train-epochs" className="text-sm font-bold text-slate-800">{canContinue ? 'Total target epochs' : 'Fine-tuning epochs'}</label><select id="train-epochs" value={epochs} disabled={running} onChange={(event) => { const value = Number(event.target.value); setEpochs(value); window.localStorage.setItem('leaflens.trainingEpochs', String(value)) }} className="ml-3 rounded-lg bg-slate-100 px-3 py-2 text-sm outline-none focus:ring-2 focus:ring-emerald-500">{[1, 2, 3, 4, 5, 8, 10].map((value) => <option key={value} value={value}>{value} {value === 1 ? 'epoch' : 'epochs'}</option>)}</select><p className="mt-2 text-xs leading-5 text-slate-500">{canContinue ? `Your target is ${epochs} total epochs. The saved checkpoint is at epoch ${status.checkpoint_epoch ?? 0}, so continuing will run ${Math.max(0, epochs - (status.checkpoint_epoch ?? 0))} more epoch${Math.max(0, epochs - (status.checkpoint_epoch ?? 0)) === 1 ? '' : 's'}.` : `This selection is remembered if you leave this screen. When continuing later, it remains the target total—not a fresh set of additional epochs.`}</p></div>
        <div><div className="flex justify-between gap-3 text-sm"><strong>{status.phase === 'idle' ? 'Training progress' : status.message}</strong><strong>{status.percent ?? 0}%</strong></div><div className="mt-2 h-3 overflow-hidden rounded-full bg-slate-200"><div className="h-full rounded-full bg-emerald-600 transition-all duration-500" style={{ width: `${Math.max(0, Math.min(100, status.percent ?? 0))}%` }} /></div>{status.epochs !== undefined && status.epochs > 0 && <div className="mt-4"><p className="mb-2 text-xs font-bold text-slate-600">Epoch checkpoints <span className="font-normal">(a dot turns green after validation and the save completes)</span></p><div className="flex flex-wrap gap-3">{Array.from({ length: status.epochs }, (_, index) => index + 1).map((epoch) => { const saved = (status.checkpoint_epochs ?? []).includes(epoch); const active = running && status.epoch === epoch; return <div key={epoch} title={saved ? `Checkpoint saved after epoch ${epoch}` : active ? `Epoch ${epoch} is in progress` : `Epoch ${epoch} not completed`} className="flex items-center gap-1.5"><span className={`grid h-8 w-8 place-items-center rounded-full border-2 text-xs font-black ${saved ? 'border-emerald-700 bg-emerald-700 text-white' : active ? 'border-amber-500 bg-amber-50 text-amber-700' : 'border-slate-300 bg-white text-slate-400'}`}>{saved ? '✓' : '•'}</span><span className="text-[10px] text-slate-500">Epoch {epoch}</span></div>})}</div></div>}{status.epoch !== undefined && status.epochs ? <p className="mt-3 text-xs text-slate-500">Epoch {status.epoch}/{status.epochs}{running && status.batch ? ` · batch ${status.batch}/${status.batches ?? 0}` : ''} · {(status.checkpoint_epochs ?? []).length} completed checkpoint{(status.checkpoint_epochs ?? []).length === 1 ? '' : 's'}</p> : null}{(status.phase === 'validating' || status.phase === 'evaluating_test' || status.phase === 'checking_plantdoc') && <p className="mt-2 rounded-lg bg-blue-50 px-3 py-2 text-xs font-semibold text-blue-900">{status.phase === 'validating' ? 'Validation in progress — checking the validation split before saving this epoch checkpoint.' : 'Training epochs are finished; held-out test evaluation is in progress.'}</p>}{status.phase === 'complete' && <p className="mt-2 rounded-lg bg-emerald-50 px-3 py-2 text-xs font-semibold text-emerald-900">Training, validation, checkpoint selection, and final test evaluation are complete.</p>}</div>
        <div className="flex flex-wrap items-center gap-2"><button type="button" onClick={() => setShowLearning(true)} className="rounded-lg border border-emerald-700 px-3 py-2 text-sm font-bold text-emerald-800 hover:bg-emerald-50">See learning metrics</button>{status.current_loss !== undefined && <span className="text-sm text-slate-700">Current batch loss: <strong>{status.current_loss.toFixed(4)}</strong></span>}</div>
        {status.checkpoint_path && <p className="break-all rounded-lg bg-slate-100 p-3 text-xs text-slate-600">Last completed checkpoint: epoch {status.checkpoint_epoch} · {status.checkpoint_path}</p>}
        {status.phase === 'interrupted' && <p role="status" className="rounded-xl bg-amber-50 p-3 text-sm text-amber-900">Training was interrupted. The model can continue from the last fully completed epoch; unfinished batches from the interrupted epoch will be repeated.</p>}
        {status.phase === 'complete' && status.test_metrics && <div className="rounded-2xl border border-emerald-200 bg-emerald-50 p-4"><h4 className="font-bold text-emerald-950">Training complete</h4><p className="mt-2 text-sm">Original held-out test{status.test_metrics.images !== undefined ? ` (${status.test_metrics.images} images)` : ''}: accuracy {(status.test_metrics.test_accuracy * 100).toFixed(2)}%, macro F1 {status.test_metrics.test_macro_f1.toFixed(4)}{status.test_metrics.test_loss !== undefined ? `, loss ${status.test_metrics.test_loss.toFixed(4)}` : ''}{status.test_metrics.mean_confidence !== undefined ? `, mean confidence ${(status.test_metrics.mean_confidence * 100).toFixed(1)}%` : ''}.</p>{status.feedback_metrics && <p className="mt-1 text-sm">Confirmed feedback fit: {status.feedback_metrics.correct}/{status.feedback_metrics.total} images matched their confirmed label. These images were used for training, so this is not an independent test score.</p>}{status.external_metrics && <p className="mt-1 text-sm">PlantDoc held-out test ({status.external_metrics.images} images, {status.external_metrics.classes} mapped classes): accuracy {(status.external_metrics.accuracy * 100).toFixed(2)}%, macro F1 {status.external_metrics.macro_f1.toFixed(4)}{status.external_metrics.loss !== undefined ? `, loss ${status.external_metrics.loss.toFixed(4)}` : ''}{status.external_metrics.mean_confidence !== undefined ? `, mean confidence ${(status.external_metrics.mean_confidence * 100).toFixed(1)}%` : ''}.</p>}</div>}
        {status.phase === 'failed' && <p role="alert" className="rounded-xl bg-rose-50 p-3 text-sm text-rose-800">Training stopped: {status.message}</p>}
        {error && <p role="alert" className="rounded-xl bg-rose-50 p-3 text-sm text-rose-800">{error}</p>}
      </div>
      <footer className="flex flex-col gap-3 px-6 py-4 sm:flex-row sm:items-center sm:justify-between sm:px-8"><span className="text-xs text-slate-500">Images are moved into the training split after their first completed epoch checkpoint.</span><div className="flex flex-wrap gap-2">{running && <button disabled={busy || status.phase === 'stopping'} onClick={() => setShowStopConfirm(true)} className="rounded-xl border border-rose-300 px-4 py-2.5 text-sm font-bold text-rose-800 hover:bg-rose-50 disabled:opacity-50">{status.phase === 'stopping' ? 'Stopping safely…' : 'Stop training'}</button>}<button disabled={running || busy || selectedImages === 0 || (dataset === 'plantdoc' && !backendUpdated)} onClick={() => startTraining(false)} className="rounded-xl bg-emerald-700 px-5 py-2.5 text-sm font-bold text-white hover:bg-emerald-800 disabled:cursor-not-allowed disabled:opacity-40">{running ? 'Training in progress…' : 'Start new fine-tuning'}</button>{canContinue && <button disabled={running || busy || epochs <= (status.checkpoint_epoch ?? 0)} onClick={() => startTraining(true)} className="rounded-xl border border-emerald-700 px-4 py-2.5 text-sm font-bold text-emerald-800 hover:bg-emerald-50 disabled:opacity-40">Continue to epoch {epochs} from checkpoint {status.checkpoint_epoch}</button>}</div></footer>
    </div>
    {showLearning && <LearningDialog status={status} onClose={() => setShowLearning(false)} />}
    {showStopConfirm && <div className="fixed inset-0 z-[60] grid place-items-center bg-slate-950/60 p-4"><section role="alertdialog" aria-modal="true" aria-labelledby="stop-title" className="w-full max-w-md rounded-2xl bg-white p-6 shadow-2xl"><h3 id="stop-title" className="text-lg font-black text-slate-900">Stop this training run?</h3><p className="mt-2 text-sm leading-6 text-slate-600">Training will stop at a safe batch or checkpoint boundary. Any updates since the last completed checkpoint will be discarded, and the saved checkpoint will remain available. Choose <strong>Continue from checkpoint</strong> to resume; starting a new run resets its optimizer and starts from the best saved model.</p><div className="mt-5 flex justify-end gap-2"><button onClick={() => setShowStopConfirm(false)} className="rounded-lg px-4 py-2 text-sm font-bold text-slate-700 hover:bg-slate-100">Keep training</button><button disabled={busy} onClick={stopTraining} className="rounded-lg bg-rose-700 px-4 py-2 text-sm font-bold text-white hover:bg-rose-800 disabled:opacity-50">{busy ? 'Requesting…' : 'Stop safely'}</button></div></section></div>}
  </section>
}

function LearningDialog({ status, onClose }: { status: TrainingStatus; onClose: () => void }) {
  useEffect(() => {
    const closeOnEscape = (event: KeyboardEvent) => { if (event.key === 'Escape') onClose() }
    window.addEventListener('keydown', closeOnEscape)
    return () => window.removeEventListener('keydown', closeOnEscape)
  }, [onClose])
  return <div className="fixed inset-0 z-50 grid place-items-center bg-slate-950/60 p-3 sm:p-6" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose() }}><section role="dialog" aria-modal="true" aria-labelledby="learning-title" className="max-h-[92vh] w-full max-w-5xl overflow-y-auto rounded-3xl bg-white p-5 shadow-2xl sm:p-7"><div className="mb-4 flex items-start justify-between gap-4"><div><p className="text-xs font-bold uppercase tracking-widest text-emerald-700">Live training monitor</p><h3 id="learning-title" className="mt-1 text-xl font-black text-emerald-950">Learning metrics and checkpoints</h3></div><button type="button" onClick={onClose} aria-label="Close learning metrics" className="rounded-lg px-3 py-2 text-lg font-bold text-slate-600 hover:bg-slate-100">×</button></div><LearningPanel status={status} /></section></div>
}

function LearningPanel({ status }: { status: TrainingStatus }) {
  const history = status.metrics_history ?? []
  return <section className="space-y-4 rounded-2xl border border-slate-200 bg-slate-50 p-4" aria-live="polite">
    <div><h4 className="font-bold text-emerald-950">Live supervised-learning metrics</h4><p className="mt-1 text-xs leading-5 text-slate-600">Loss is weighted cross-entropy; accuracy/confidence are measured from model predictions. This is supervised learning, not reinforcement learning, so there is no reward signal to display.</p></div>
    <div className="grid gap-3 sm:grid-cols-3"><StatCard label="Running train loss" value={status.train_loss === undefined ? '—' : status.train_loss.toFixed(4)} /><StatCard label="Running train accuracy" value={status.train_accuracy === undefined ? '—' : `${(status.train_accuracy * 100).toFixed(2)}%`} /><StatCard label="Latest validation accuracy" value={status.validation_accuracy === undefined ? '—' : `${(status.validation_accuracy * 100).toFixed(2)}%`} /></div>
    <div className="grid gap-4 lg:grid-cols-2"><MetricChart title="Loss by epoch (lower is better)" rows={history} fields={[['train_loss', 'Train'], ['validation_loss', 'Original validation'], ['external_validation_loss', 'PlantDoc validation']]} /><MetricChart title="Accuracy by epoch (higher is better)" rows={history} fields={[['train_accuracy', 'Train'], ['validation_accuracy', 'Original validation'], ['external_validation_accuracy', 'PlantDoc validation']]} /><MetricChart title="Validation confidence" rows={history} fields={[['validation_confidence', 'Original validation'], ['external_validation_confidence', 'PlantDoc validation']]} /><MetricChart title="Validation macro F1" rows={history} fields={[['validation_macro_f1', 'Original validation'], ['external_validation_macro_f1', 'PlantDoc validation']]} /></div>
    <div className="rounded-xl bg-white p-3 text-xs leading-5 text-slate-600"><strong className="text-slate-800">Activation function:</strong> ResNet-18 uses ReLU in its hidden layers, f(x) = max(0, x). It is part of the model architecture, not a training reward or an accuracy metric.{status.validation_confidence !== undefined && <> Latest original validation mean top-class confidence: <strong>{(status.validation_confidence * 100).toFixed(1)}%</strong>.</>}</div>
    {history.length === 0 && <p className="text-xs text-slate-500">Epoch charts appear after the first validation pass.</p>}
  </section>
}

function MetricChart({ title, rows, fields }: { title: string; rows: EpochMetrics[]; fields: [keyof EpochMetrics, string][] }) {
  const colors = ['#047857', '#2563eb', '#d97706']
  const epochs = rows.map((row) => row.epoch).filter((value) => typeof value === 'number')
  const firstEpoch = epochs.length ? Math.min(...epochs) : 1
  const lastEpoch = epochs.length ? Math.max(...epochs) : 1
  const series = fields.map(([field, label], index) => ({ label, color: colors[index], values: rows.flatMap((row) => typeof row[field] === 'number' ? [{ epoch: row.epoch, value: row[field] as number }] : []) })).filter((item) => item.values.length)
  const all = series.flatMap((item) => item.values.map((point) => point.value))
  const min = all.length ? Math.min(...all) : 0
  const max = all.length ? Math.max(...all) : 1
  const spread = max - min || Math.max(Math.abs(max) * 0.1, 0.1)
  const yLabel = title.toLowerCase().includes('loss') ? 'Loss' : title.toLowerCase().includes('accuracy') ? 'Accuracy' : title.toLowerCase().includes('confidence') ? 'Confidence' : 'Macro F1'
  const chartX = (epoch: number) => 48 + (lastEpoch === firstEpoch ? 0 : (epoch - firstEpoch) / (lastEpoch - firstEpoch) * 270)
  const chartY = (value: number) => 108 - ((value - min) / spread) * 82
  return <div className="rounded-xl bg-white p-3"><h5 className="text-sm font-bold text-slate-800">{title}</h5>{series.length ? <svg role="img" aria-label={`${title}, plotted against epoch`} viewBox="0 0 340 150" className="mt-2 h-36 w-full"><path d="M48 16V108H320" fill="none" stroke="#94a3b8" strokeWidth="1" /><text x="44" y="19" textAnchor="end" className="fill-slate-500" fontSize="9">{max.toPrecision(3)}</text><text x="44" y="108" textAnchor="end" className="fill-slate-500" fontSize="9">{min.toPrecision(3)}</text>{epochs.map((epoch) => <g key={epoch}><path d={`M${chartX(epoch)} 108v4`} stroke="#94a3b8" /><text x={chartX(epoch)} y="124" textAnchor="middle" className="fill-slate-500" fontSize="9">{epoch}</text></g>)}{series.map((item) => { const points = item.values.map((point) => `${chartX(point.epoch)},${chartY(point.value)}`).join(' '); return <g key={item.label}><polyline points={points} fill="none" stroke={item.color} strokeWidth="2.5" strokeLinejoin="round" strokeLinecap="round" />{item.values.map((point) => <circle key={`${item.label}-${point.epoch}`} cx={chartX(point.epoch)} cy={chartY(point.value)} r="3" fill={item.color} />)}</g>})}<text x="184" y="144" textAnchor="middle" className="fill-slate-600" fontSize="10">Epoch</text><text x="12" y="64" textAnchor="middle" transform="rotate(-90 12 64)" className="fill-slate-600" fontSize="10">{yLabel}</text></svg> : <p className="py-8 text-center text-xs text-slate-500">{rows.length ? 'This metric was not recorded for the selected training run.' : 'No epoch data yet.'}</p>}<div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-slate-600">{series.map((item) => <span key={item.label}><i className="mr-1 inline-block h-2 w-2 rounded-full" style={{ backgroundColor: item.color }} />{item.label}</span>)}</div></div>
}

function StatCard({ label, value }: { label: string; value: string }) {
  return <div className="rounded-xl bg-slate-100 p-3"><p className="text-xs font-semibold text-slate-500">{label}</p><p className="mt-1 text-lg font-black text-emerald-950">{value}</p></div>
}

function FeedbackPanel({ result, file, classes }: { result: ApiResponse; file: File | null; classes: ClassOption[] }) {
  const [showConfirmation, setShowConfirmation] = useState(false)
  const [actualCrop, setActualCrop] = useState(result.prediction.crop)
  const [actualCondition, setActualCondition] = useState(result.prediction.condition)
  const [message, setMessage] = useState('')
  const [saving, setSaving] = useState(false)
  const [saved, setSaved] = useState(false)
  const availableClasses = Array.isArray(classes) ? classes : []
  const crops = [...new Set(availableClasses.map((item) => item.crop))].sort()
  const conditions = availableClasses.filter((item) => item.crop === actualCrop)
  const actualLabel = conditions.find((item) => item.condition === actualCondition)?.label ?? ''
  async function submit() {
    if (!file) return
    if (!actualLabel) { setMessage('Choose both a crop and condition from the model classes.'); return }
    setSaving(true); setMessage('')
    try {
      const body = new FormData()
      body.append('image', file); body.append('verdict', actualLabel === result.prediction.label ? 'correct' : 'wrong')
      body.append('predicted_label', result.prediction.label)
      body.append('actual_label', actualLabel)
      const response = await fetch(`${API_URL}/api/feedback`, { method: 'POST', body })
      const payload = await response.json()
      if (!response.ok) throw new Error(payload.detail ?? 'Feedback could not be saved.')
      setMessage(`Saved as ${actualCrop} · ${actualCondition}. It will be included in the next supervised retraining run.`)
      setSaved(true)
      setShowConfirmation(false)
    } catch (error) { setMessage(error instanceof Error ? error.message : 'Feedback could not be saved.') }
    finally { setSaving(false) }
  }
  return <div className="mt-7 border-t border-white/15 pt-5"><p className="text-sm font-bold text-emerald-200">Confirm the crop and condition</p><p className="mt-1 text-xs leading-5 text-emerald-100/65">Check both parts before saving this label for supervised retraining.</p>
    {saved ? <div className="mt-3 rounded-xl bg-emerald-300/15 p-3 text-sm leading-5 text-emerald-100"><strong className="block text-emerald-200">Feedback confirmed</strong>{message}</div> : <div className="mt-3"><button disabled={saving} onClick={() => setShowConfirmation(true)} className="inline-flex items-center gap-2 rounded-lg bg-emerald-300 px-3 py-2 text-sm font-bold text-emerald-950 disabled:opacity-70">Review crop and condition</button></div>}
    {!saved && message && <p className="mt-3 rounded-lg bg-white/10 p-2 text-xs leading-5 text-emerald-100">{message}</p>}
    {showConfirmation && <CropConditionPicker classes={availableClasses} crops={crops} crop={actualCrop} condition={actualCondition} saving={saving} onCrop={(crop) => { setActualCrop(crop); setActualCondition('') }} onCondition={setActualCondition} onSave={submit} onClose={() => setShowConfirmation(false)} />}
  </div>
}

function FeedbackClassPicker({ classes, actualLabel, search, saving, onSearch, onChoose, onSave, onClose }: { classes: ClassOption[]; actualLabel: string; search: string; saving: boolean; onSearch: (value: string) => void; onChoose: (value: string) => void; onSave: () => void; onClose: () => void }) {
  const matches = classes.filter((item) => `${item.crop} ${item.condition}`.toLowerCase().includes(search.toLowerCase()))
  const selected = classes.find((item) => item.label === actualLabel)
  return <div role="dialog" aria-modal="true" aria-labelledby="feedback-heading" onMouseDown={onClose} className="fixed inset-0 z-50 grid place-items-center bg-slate-950/55 p-4 backdrop-blur-sm">
    <section onMouseDown={(event) => event.stopPropagation()} className="flex h-[82vh] w-full max-w-xl flex-col overflow-hidden rounded-3xl bg-white text-slate-900 shadow-2xl">
      <header className="flex items-start justify-between border-b border-slate-200 px-6 py-5"><div><p className="text-xs font-bold uppercase tracking-[.17em] text-rose-700">Correct the prediction</p><h3 id="feedback-heading" className="mt-1 text-xl font-black text-emerald-950">Choose the actual class</h3><p className="mt-1 text-sm text-slate-600">Search all 38 classes, then confirm the label you know is correct.</p></div><button onClick={onClose} aria-label="Close" className="rounded-lg px-3 py-1 text-2xl text-slate-500 hover:bg-slate-100">×</button></header>
      {classes.length ? <><div className="border-b border-slate-200 p-5"><input autoFocus value={search} onChange={(event) => onSearch(event.target.value)} placeholder="Search e.g. strawberry healthy" className="w-full rounded-xl border border-slate-300 bg-slate-50 px-4 py-3 text-sm outline-none ring-emerald-600 focus:ring-2" /></div><div className="min-h-0 flex-1 overflow-y-auto p-4">{matches.map((item) => <button key={item.label} onClick={() => onChoose(item.label)} className={`mb-1 block w-full rounded-xl px-4 py-3 text-left text-sm transition ${actualLabel === item.label ? 'bg-emerald-100 font-bold text-emerald-950 ring-1 ring-emerald-500' : 'hover:bg-slate-100'}`}>{item.crop} · {item.condition}</button>)}{matches.length === 0 && <p className="p-5 text-center text-sm text-slate-500">No matching class.</p>}</div><footer className="border-t border-slate-200 px-6 py-4"><p className="mb-3 text-sm text-slate-600">{selected ? <>Selected: <strong>{selected.crop} · {selected.condition}</strong></> : 'Select one class to enable confirmation.'}</p><div className="flex gap-2"><button disabled={saving || !actualLabel} onClick={onSave} className="inline-flex items-center gap-2 rounded-xl bg-rose-600 px-4 py-2.5 text-sm font-bold text-white disabled:cursor-not-allowed disabled:opacity-40">{saving ? <><span className="h-4 w-4 animate-spin rounded-full border-2 border-white/40 border-t-white" />Saving image and label…</> : 'Save corrected label'}</button><button disabled={saving} onClick={onClose} className="rounded-xl border border-slate-300 px-4 py-2.5 text-sm font-bold disabled:opacity-50">Cancel</button></div></footer></> : <div className="p-6"><p className="rounded-lg bg-amber-100 p-3 text-sm text-amber-950">The label list is unavailable. Restart the Python API, then refresh this page.</p></div>}</section>
  </div>
}

function CropConditionPicker({ classes, crops, crop, condition, saving, onCrop, onCondition, onSave, onClose }: { classes: ClassOption[]; crops: string[]; crop: string; condition: string; saving: boolean; onCrop: (value: string) => void; onCondition: (value: string) => void; onSave: () => void; onClose: () => void }) {
  const conditions = classes.filter((item) => item.crop === crop)
  const selected = conditions.find((item) => item.condition === condition)
  return <div role="dialog" aria-modal="true" aria-labelledby="feedback-heading" onMouseDown={onClose} className="fixed inset-0 z-50 grid place-items-center bg-slate-950/55 p-4 backdrop-blur-sm">
    <section onMouseDown={(event) => event.stopPropagation()} className="w-full max-w-xl overflow-hidden rounded-3xl bg-white text-slate-900 shadow-2xl">
      <header className="flex items-start justify-between border-b border-slate-200 px-6 py-5"><div><p className="text-xs font-bold uppercase tracking-[.17em] text-emerald-700">Confirm the full label</p><h3 id="feedback-heading" className="mt-1 text-xl font-black text-emerald-950">Is the crop and condition correct?</h3><p className="mt-1 text-sm text-slate-600">Choose the crop first, then its condition.</p></div><button onClick={onClose} aria-label="Close" className="rounded-lg px-3 py-1 text-2xl text-slate-500 hover:bg-slate-100">×</button></header>
      {classes.length ? <><div className="grid gap-4 p-6"><label className="text-sm font-bold text-slate-700">Crop<select autoFocus value={crop} onChange={(event) => onCrop(event.target.value)} className="mt-2 block w-full rounded-xl border border-slate-300 bg-slate-50 px-4 py-3 font-normal outline-none focus:ring-2 focus:ring-emerald-600"><option value="">Choose crop</option>{crops.map((item) => <option key={item} value={item}>{item}</option>)}</select></label><label className="text-sm font-bold text-slate-700">Condition / disease<select value={condition} onChange={(event) => onCondition(event.target.value)} disabled={!crop} className="mt-2 block w-full rounded-xl border border-slate-300 bg-slate-50 px-4 py-3 font-normal outline-none focus:ring-2 focus:ring-emerald-600 disabled:opacity-50"><option value="">Choose condition</option>{conditions.map((item) => <option key={item.label} value={item.condition}>{item.condition}</option>)}</select></label></div><footer className="border-t border-slate-200 px-6 py-4"><p className="mb-3 text-sm text-slate-600">{selected ? <>Saving as: <strong>{selected.crop} · {selected.condition}</strong></> : 'Choose both fields to confirm the exact model class.'}</p><div className="flex gap-2"><button disabled={saving || !selected} onClick={onSave} className="inline-flex items-center gap-2 rounded-xl bg-emerald-700 px-4 py-2.5 text-sm font-bold text-white disabled:cursor-not-allowed disabled:opacity-40">{saving ? 'Saving confirmed label…' : 'Confirm and save label'}</button><button disabled={saving} onClick={onClose} className="rounded-xl border border-slate-300 px-4 py-2.5 text-sm font-bold disabled:opacity-50">Cancel</button></div></footer></> : <div className="p-6"><p className="rounded-lg bg-amber-100 p-3 text-sm text-amber-950">The label list is unavailable. Restart the Python API, then refresh this page.</p></div>}
    </section>
  </div>
}

function CropPickerModal({ crops, selectedCrop, onSelect, onSkip, onClose }: { crops: string[]; selectedCrop: string; onSelect: (crop: string) => void; onSkip: () => void; onClose: () => void }) {
  return <div role="dialog" aria-modal="true" aria-labelledby="crop-picker-title" onMouseDown={onClose} className="fixed inset-0 z-50 grid place-items-center bg-slate-950/55 p-4 backdrop-blur-sm">
    <section onMouseDown={(event) => event.stopPropagation()} className="w-full max-w-lg overflow-hidden rounded-3xl bg-white text-slate-900 shadow-2xl">
      <header className="flex items-start justify-between border-b border-slate-200 px-6 py-5"><div><p className="text-xs font-bold uppercase tracking-[.17em] text-emerald-700">Optional crop filter</p><h3 id="crop-picker-title" className="mt-1 text-xl font-black text-emerald-950">Which crop is in the picture?</h3><p className="mt-1 text-sm text-slate-600">Selecting a crop limits the disease choices. The model will not verify the crop itself.</p></div><button onClick={onClose} aria-label="Close crop selection" className="rounded-lg px-3 py-1 text-2xl text-slate-500 hover:bg-slate-100">×</button></header>
      {crops.length ? <><div className="grid max-h-[55vh] grid-cols-1 gap-2 overflow-y-auto p-5 sm:grid-cols-2">{crops.map((crop) => <button key={crop} onClick={() => onSelect(crop)} className={`rounded-xl border px-4 py-3 text-left text-sm font-semibold ${selectedCrop === crop ? 'border-emerald-600 bg-emerald-50 text-emerald-950' : 'border-slate-200 hover:border-emerald-400 hover:bg-emerald-50/50'}`}>{crop}</button>)}</div><footer className="flex flex-wrap justify-between gap-2 border-t border-slate-200 px-6 py-4"><button onClick={onSkip} className="rounded-xl border border-slate-300 px-4 py-2.5 text-sm font-bold text-slate-700 hover:bg-slate-50">Skip crop selection</button><button onClick={onClose} className="rounded-xl bg-emerald-700 px-4 py-2.5 text-sm font-bold text-white hover:bg-emerald-800">Cancel</button></footer></> : <div className="p-6"><p className="rounded-xl bg-amber-50 p-4 text-sm leading-6 text-amber-900">Crop names could not be loaded from the API. You can still close this window and classify across all classes, or restart the backend and reload to enable crop filtering.</p><button onClick={onSkip} className="mt-4 rounded-xl border border-slate-300 px-4 py-2.5 text-sm font-bold text-slate-700 hover:bg-slate-50">Continue without crop</button></div>}
    </section>
  </div>
}

function ClassificationsModal({ onClose }: { onClose: () => void }) {
  const [query, setQuery] = useState('')
  const filtered = classifications.filter((item) => `${item.crop} ${item.name} ${item.kind}`.toLowerCase().includes(query.toLowerCase()))
  const groups = filtered.reduce<Record<string, typeof classifications>>((result, item) => {
    result[item.crop] ??= []; result[item.crop].push(item); return result
  }, {})
  const tone: Record<string, string> = {
    Healthy: 'bg-emerald-100 text-emerald-800',
    'Fungal disease': 'bg-orange-100 text-orange-800',
    'Bacterial disease': 'bg-rose-100 text-rose-800',
    'Viral disease': 'bg-violet-100 text-violet-800',
    'Pest damage': 'bg-amber-100 text-amber-800',
    'Disease complex': 'bg-slate-200 text-slate-800',
  }
  return <div role="dialog" aria-modal="true" aria-labelledby="classes-heading" onMouseDown={onClose} className="fixed inset-0 z-50 grid place-items-center bg-slate-950/55 p-4 backdrop-blur-sm">
    <section onMouseDown={(event) => event.stopPropagation()} className="flex h-[82vh] w-full max-w-5xl flex-col overflow-hidden rounded-3xl bg-slate-50 shadow-2xl">
      <header className="flex items-start justify-between border-b border-slate-200 bg-white px-6 py-5"><div><p className="text-xs font-bold uppercase tracking-[.17em] text-emerald-700">Dataset class guide</p><h3 id="classes-heading" className="mt-1 text-2xl font-black text-emerald-950">The 38 crop-condition classes</h3><p className="mt-1 max-w-2xl text-sm text-slate-600">These are the labels the model can predict. Descriptions are short educational summaries of each dataset category, not diagnoses or treatment recommendations.</p></div><button onClick={onClose} aria-label="Close class guide" className="rounded-lg px-3 py-1 text-2xl text-slate-500 hover:bg-slate-100 hover:text-slate-900">×</button></header>
      <div className="border-b border-slate-200 bg-white px-6 py-4"><input autoFocus value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search crop, condition, or type…" className="w-full rounded-xl border border-slate-300 bg-slate-50 px-4 py-3 text-sm outline-none ring-emerald-600 focus:ring-2" /></div>
      <div className="overflow-y-auto px-6 py-5"><p className="mb-4 text-sm font-semibold text-slate-500">Showing {filtered.length} of 38 classes</p>
        <div className="space-y-7">{Object.entries(groups).map(([crop, entries]) => <section key={crop}><h4 className="mb-3 text-lg font-black text-emerald-950">{crop}</h4><div className="grid gap-3 md:grid-cols-2">{entries.map((item) => <article key={`${item.crop}-${item.name}`} className="rounded-2xl border border-slate-200 bg-white p-4"><div className="flex flex-wrap items-start justify-between gap-2"><h5 className="font-bold text-slate-900">{item.name}</h5><span className={`rounded-full px-2.5 py-1 text-xs font-bold ${tone[item.kind]}`}>{item.kind}</span></div><p className="mt-3 text-sm leading-6 text-slate-600">{item.description}</p></article>)}</div></section>)}</div>
        {filtered.length === 0 && <p className="py-12 text-center text-slate-500">No classes match that search.</p>}
      </div>
    </section>
  </div>
}

function ResultPanel({ result }: { result: ApiResponse }) {
  const { prediction } = result
  return <div className="mt-7">
    <div className={`inline-flex rounded-full px-3 py-1 text-sm font-bold ${prediction.is_healthy ? 'bg-emerald-400/20 text-emerald-200' : 'bg-rose-400/20 text-rose-100'}`}>
      {prediction.is_healthy ? 'Predicted healthy leaf' : 'Predicted disease condition'}
    </div>
    <h4 className="mt-5 text-3xl font-black leading-tight">{prediction.condition}</h4>
    <p className="mt-2 text-lg text-emerald-100">Crop: {prediction.crop}</p>
    <div className="mt-7 rounded-2xl bg-white/10 p-4"><div className="flex justify-between text-sm"><span>Model confidence</span><strong>{prediction.confidence.toFixed(2)}%</strong></div>
      <div className="mt-3 h-3 overflow-hidden rounded-full bg-white/15"><div className="h-full rounded-full bg-emerald-300" style={{ width: `${prediction.confidence}%` }} /></div></div>
    <div className="mt-7"><p className="mb-3 text-sm font-bold uppercase tracking-wider text-emerald-300">Top matches</p>
      <ol className="space-y-2">{result.top_predictions.map((item) => <li key={item.label} className="flex items-center justify-between rounded-xl bg-white/10 px-3 py-2 text-sm"><span className="pr-3">{item.crop} · {item.condition}</span><strong>{item.confidence.toFixed(1)}%</strong></li>)}</ol>
    </div>
    {result.crop_scope && <p className="mt-3 text-xs text-emerald-100/65">Condition prediction is restricted to the selected crop: {result.crop_scope}. The model does not independently verify the crop selection.</p>}
    <p className="mt-2 text-xs text-emerald-100/65">Model: {result.model}</p>
  </div>
}
