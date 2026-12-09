import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { fileURLToPath } from 'node:url';

const repoRoot = fileURLToPath(new URL('..', import.meta.url));

// Lessons import the real Python sources (?raw) so the code shown on the site
// is the code that the tests run. `@py` points at the repository root.
export default defineConfig({
  plugins: [react()],
  base: './',
  resolve: { alias: { '@py': repoRoot, '@': fileURLToPath(new URL('./src', import.meta.url)) } },
  server: { port: 5173, fs: { allow: [repoRoot] } },
  preview: { port: 4173 },
  build: { chunkSizeWarningLimit: 1500 },
  test: { environment: 'node', include: ['src/**/*.test.ts'] },
} as never);
