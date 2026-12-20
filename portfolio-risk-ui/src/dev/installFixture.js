// Development only. main.jsx imports this when the URL has ?fixture=stress, so
// /app?fixture=stress opens on the stress fixture without a backend.
import axios from 'axios'
import { stressInputs, stressResponse } from './stressFixture'

// Read once by useAnalysis for its starting inputs and first run.
globalThis.__VARENSE_FIXTURE__ = stressInputs

const networkAdapter = axios.getAdapter(axios.defaults.adapter)
axios.defaults.adapter = async config => {
  const data = stressResponse(config.url)
  if (!data) return networkAdapter(config)
  await new Promise(resolve => setTimeout(resolve, 250))
  return { data, status: 200, statusText: 'OK', headers: {}, config }
}

const networkFetch = window.fetch.bind(window)
window.fetch = (input, init) => {
  const data = stressResponse(String(input?.url ?? input))
  return data ? Promise.resolve(Response.json(data)) : networkFetch(input, init)
}
