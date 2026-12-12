import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

// The same headers are set in vercel.json. They isolate the page, which is what
// browsers require before WebAssembly may use several threads.
const headers = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

export default defineConfig({
  plugins: [react()],
  worker: { format: 'es' },
  server: { headers },
  preview: { headers },
  optimizeDeps: { exclude: ['onnxruntime-web', '@contentauth/c2pa-web'] },
  build: { target: 'es2022', chunkSizeWarningLimit: 900 },
});
