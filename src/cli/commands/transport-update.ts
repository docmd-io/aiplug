/**
 * aiplug transport update <name> [--model=...] [--api-key=...] [--base-url=...]
 *
 * Changes only the fields that are passed. Anything omitted (for example the
 * API key when only the model changes) is left exactly as it was.
 */

import { readGlobal, writeGlobal } from './transport-shared.js';
import { print, printOK, makeOutput, printError, readArg } from '../output.js';

export async function cmdTransportUpdate(opts: { json: boolean; args: string[] }): Promise<void> {
  const out = makeOutput(opts.json);
  const positional = opts.args.filter((a) => !a.startsWith('--'));
  const name = positional[0];
  if (!name) printError('INVALID_CONFIGURATION', 'transport update requires a name');

  const cfg = readGlobal();
  const entry = cfg.transports[name];
  if (!entry) printError('INVALID_CONFIGURATION', `Transport "${name}" is not configured`);

  const model = readArg('--model', opts.args);
  const apiKey = readArg('--api-key', opts.args);
  const baseURL = readArg('--base-url', opts.args);

  if (model !== undefined && model !== '') entry.model = model;
  if (apiKey !== undefined && apiKey !== '') entry.apiKey = apiKey;
  if (baseURL !== undefined && baseURL !== '') entry.baseURL = baseURL;

  writeGlobal(cfg);
  if (out.json) print(out, { ok: true, name, model: entry.model ?? null });
  else printOK(out, `Updated transport "${name}"`);
}
