import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App.jsx'
import './styles/globals.css'
import { startPointerLight } from './utils/pointerLight'
import { startSettings } from './utils/settings'

startSettings()
startPointerLight()

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
)
