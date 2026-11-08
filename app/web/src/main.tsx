import { Component, ErrorInfo, ReactNode, StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import App from './App'
import './index.css'

class AppErrorBoundary extends Component<{ children: ReactNode }, { hasError: boolean }> {
  state = { hasError: false }

  static getDerivedStateFromError() { return { hasError: true } }

  componentDidCatch(error: Error, _info: ErrorInfo) {
    console.error('LeafLens render error:', error)
  }

  render() {
    if (this.state.hasError) return <main className="grid min-h-screen place-items-center bg-slate-50 p-6 text-slate-900"><section className="max-w-lg rounded-2xl bg-white p-6 shadow"><h1 className="text-xl font-bold text-emerald-950">LeafLens could not display this screen</h1><p className="mt-2 text-sm text-slate-600">The training monitor hit a display error. Reload the page; your last saved checkpoint remains on disk.</p><button className="mt-4 rounded-lg bg-emerald-700 px-4 py-2 text-sm font-bold text-white" onClick={() => window.location.reload()}>Reload app</button></section></main>
    return this.props.children
  }
}

createRoot(document.getElementById('root')!).render(
  <StrictMode><AppErrorBoundary><App /></AppErrorBoundary></StrictMode>,
)
