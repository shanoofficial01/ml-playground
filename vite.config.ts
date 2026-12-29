import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
// `base: './'` keeps asset URLs relative so the build works on GitHub Pages
// (served from /ml-playground/) as well as from any static host root.
export default defineConfig({
  base: './',
  plugins: [react()],
})
