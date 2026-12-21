import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { defineConfig, type Plugin } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const MAX_INITIAL_ENTRY_GZ_BYTES = 350 * 1024;
const GZIP_EXTS = new Set(['.html', '.js', '.css', '.svg', '.json']);

function walkFiles(dir: string): string[] {
  const results: string[] = [];
  if (!fs.existsSync(dir)) return results;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...walkFiles(full));
    } else if (entry.isFile()) {
      results.push(full);
    }
  }
  return results;
}

function preGzipAndBudgetPlugin(): Plugin {
  let outDir = path.resolve(__dirname, 'dist');
  return {
    name: 'cinder-pre-gzip-and-budget',
    apply: 'build',
    configResolved(config) {
      outDir = path.resolve(__dirname, config.build.outDir);
    },
    closeBundle() {
      const files = walkFiles(outDir);
      let gzCount = 0;
      for (const file of files) {
        const ext = path.extname(file).toLowerCase();
        if (!GZIP_EXTS.has(ext) || file.endsWith('.gz')) continue;
        const raw = fs.readFileSync(file);
        if (raw.byteLength < 256) continue;
        const gz = zlib.gzipSync(raw, { level: 9 });
        fs.writeFileSync(`${file}.gz`, gz);
        gzCount++;
      }

      const indexPath = path.join(outDir, 'index.html');
      if (!fs.existsSync(indexPath)) {
        throw new Error(`Missing built index.html at ${indexPath}`);
      }
      const html = fs.readFileSync(indexPath, 'utf8');
      const entryRefs = new Set<string>();
      const attrRe = /(?:src|href)=["']([^"']+\.(?:js|css))["']/g;
      let match: RegExpExecArray | null;
      while ((match = attrRe.exec(html)) !== null) {
        const ref = match[1];
        if (ref) entryRefs.add(ref.replace(/^\/+/, ''));
      }

      if (entryRefs.size === 0) {
        throw new Error('No initial JS/CSS entry assets referenced in dist/index.html');
      }

      let entryRawBytes = 0;
      let entryGzBytes = 0;
      const details: string[] = [];
      for (const rel of entryRefs) {
        const full = path.join(outDir, rel);
        if (!fs.existsSync(full)) {
          throw new Error(`Referenced entry asset missing: ${full}`);
        }
        const buf = fs.readFileSync(full);
        const gzPath = `${full}.gz`;
        const gzSize = fs.existsSync(gzPath)
          ? fs.statSync(gzPath).size
          : zlib.gzipSync(buf, { level: 9 }).byteLength;
        entryRawBytes += buf.byteLength;
        entryGzBytes += gzSize;
        details.push(`${rel}: ${(gzSize / 1024).toFixed(1)} KB gz`);
      }

      const kbGz = (entryGzBytes / 1024).toFixed(1);
      const kbRaw = (entryRawBytes / 1024).toFixed(1);
      console.log(
        `[cinder-webui] pre-gzipped ${gzCount} assets; initial entry: ${kbGz} KB gz (${kbRaw} KB raw) [${details.join(', ')}]`
      );

      if (entryGzBytes >= MAX_INITIAL_ENTRY_GZ_BYTES) {
        throw new Error(
          `Initial entry JS+CSS gzipped size ${kbGz} KB exceeds 350 KB budget (${MAX_INITIAL_ENTRY_GZ_BYTES} bytes)`
        );
      }
    },
  };
}

export default defineConfig({
  plugins: [
    tailwindcss(),
    react({
      babel: {
        plugins: ['babel-plugin-react-compiler'],
      },
    }),
    preGzipAndBudgetPlugin(),
  ],
  server: {
    port: 5173,
    proxy: {
      '/v1': 'http://127.0.0.1:18080',
      '/api': 'http://127.0.0.1:18080',
      '/slots': 'http://127.0.0.1:18080',
      '/metrics': 'http://127.0.0.1:18080',
      '/health': 'http://127.0.0.1:18080',
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    sourcemap: false,
    target: 'es2022',
    chunkSizeWarningLimit: 850,
  },
});
