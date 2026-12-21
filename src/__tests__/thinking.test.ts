/**
 * Cross-provider thinking/reasoning control tests.
 *
 * Verifies:
 *  - Leaving `thinking` unset preserves every provider's native default (no forced default in aiplug).
 *  - Passing `thinking: false` or `'none'` disables thinking safely on reasoning-capable models
 *    without injecting unsupported fields onto non-reasoning models like `gpt-4o-mini` or `claude-3-5-haiku`.
 *  - Passing `thinking: true` / `'low'` / `'high'` / `{ budgetTokens }` maps cleanly to each vendor's wire format.
 */

import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { OpenAITransport } from '../providers/openai/index.js';
import { AnthropicTransport } from '../providers/anthropic/index.js';
import { GeminiTransport } from '../providers/gemini/index.js';
import { METADATA as GEMINI_META } from '../providers/gemini/capabilities.js';
import { OllamaTransport } from '../providers/ollama/index.js';
import { METADATA as OLLAMA_META } from '../providers/ollama/capabilities.js';
import { MinimaxTransport } from '../providers/minimax/index.js';
import type { ChatRequest, ThinkingOption } from '../types.js';

function req(model: string, thinking?: ThinkingOption, providerOptions?: Record<string, unknown>): ChatRequest {
  return {
    model,
    messages: [{ role: 'user', content: 'hello' }],
    ...(thinking !== undefined ? { thinking } : {}),
    ...(providerOptions ? { providerOptions } : {}),
  };
}

describe('Cross-provider thinking control', () => {
  it('OpenAI: leaves body untouched when thinking is unset and avoids 400 on gpt-4o-mini when false', () => {
    const t = new OpenAITransport({ transport: 'openai', apiKey: 'sk-test', model: 'gpt-4o-mini' });
    const inner = t as unknown as { buildBody(r: ChatRequest): Record<string, unknown> };

    const unset = inner.buildBody(req('gpt-5.2'));
    assert.equal(unset['reasoning_effort'], undefined);

    const disabledNonReasoning = inner.buildBody(req('gpt-4o-mini', false));
    assert.equal(disabledNonReasoning['reasoning_effort'], undefined);
    assert.equal(disabledNonReasoning['reasoning'], undefined);

    const disabledGpt52 = inner.buildBody(req('gpt-5.2', false));
    assert.equal(disabledGpt52['reasoning_effort'], 'none');

    const disabledGpt5 = inner.buildBody(req('gpt-5', false));
    assert.equal(disabledGpt5['reasoning_effort'], 'minimal');

    const disabledO3 = inner.buildBody(req('o3-mini', 'none'));
    assert.equal(disabledO3['reasoning_effort'], 'low');

    const enabledHigh = inner.buildBody(req('gpt-5.2', 'high'));
    assert.equal(enabledHigh['reasoning_effort'], 'high');
  });

  it('DashScope / Qwen3: maps thinking to enable_thinking', () => {
    const t = new OpenAITransport({
      transport: 'dashscope',
      apiKey: 'sk-test',
      baseURL: 'https://dashscope-intl.aliyuncs.com/compatible-mode/v1',
      model: 'qwen3-32b',
    });
    const inner = t as unknown as { buildBody(r: ChatRequest): Record<string, unknown> };

    assert.equal(inner.buildBody(req('qwen3-32b', false))['enable_thinking'], false);
    assert.equal(inner.buildBody(req('qwen3-32b', true))['enable_thinking'], true);
  });

  it('Anthropic: disables cleanly on Claude 4, omits on legacy Haiku, and sets budget when enabled', () => {
    const t = new AnthropicTransport({ transport: 'anthropic', apiKey: 'sk-ant', model: 'claude-sonnet-4-5' });
    const inner = t as unknown as { buildBody(r: ChatRequest): Record<string, unknown> };

    assert.equal(inner.buildBody(req('claude-sonnet-4-5'))['thinking'], undefined);
    assert.deepEqual(inner.buildBody(req('claude-sonnet-4-5', false))['thinking'], { type: 'disabled' });
    assert.equal(inner.buildBody(req('claude-3-5-haiku-20241022', false))['thinking'], undefined);

    const enabled = inner.buildBody({
      ...req('claude-sonnet-4-5', 'low'),
      sampling: { maxTokens: 1024, temperature: 0.2 },
    });
    assert.deepEqual(enabled['thinking'], { type: 'enabled', budget_tokens: 2048 });
    assert.equal(enabled['max_tokens'], 3072);
    assert.equal(enabled['temperature'], undefined);
  });

  it('Gemini: maps thinking to generationConfig.thinkingConfig on 2.5/3 models', () => {
    class TestGemini extends GeminiTransport {
      constructor() {
        super({ transport: 'gemini', apiKey: 'AIza-test', model: 'gemini-2.5-flash' }, GEMINI_META);
      }
      public exposeBuildBody(r: ChatRequest) {
        return this.buildBody(r);
      }
    }
    const t = new TestGemini();

    assert.equal(t.exposeBuildBody(req('gemini-2.5-flash'))['generationConfig'], undefined);
    assert.deepEqual(
      (t.exposeBuildBody(req('gemini-2.5-flash', false))['generationConfig'] as Record<string, unknown>)['thinkingConfig'],
      { thinkingBudget: 0 },
    );
    assert.equal(t.exposeBuildBody(req('gemini-1.5-flash', false))['generationConfig'], undefined);
    assert.deepEqual(
      (t.exposeBuildBody(req('gemini-2.5-flash', { enabled: true, budgetTokens: 3000 }))['generationConfig'] as Record<string, unknown>)['thinkingConfig'],
      { thinkingBudget: 3000 },
    );
  });

  it('Ollama: sets native think boolean only when thinking is explicitly configured', () => {
    class TestOllama extends OllamaTransport {
      constructor() {
        super({ transport: 'ollama', model: 'qwen3:8b' }, OLLAMA_META);
      }
      public exposeBuildChatBody(r: ChatRequest, stream: boolean) {
        return this.buildChatBody(r, stream);
      }
    }
    const t = new TestOllama();

    assert.equal(t.exposeBuildChatBody(req('qwen3:8b'), true)['think'], undefined);
    assert.equal(t.exposeBuildChatBody(req('qwen3:8b', false), true)['think'], false);
    assert.equal(t.exposeBuildChatBody(req('qwen3:8b', true), false)['think'], true);
  });

  it('MiniMax: disables thinking when thinking: false while keeping adaptive default when unset', () => {
    const t = new MinimaxTransport({
      transport: 'minimax',
      apiKey: 'sk-test',
      baseURL: 'https://api.minimax.io/v1',
      model: 'MiniMax-M3',
    });
    const inner = t as unknown as { buildBody(r: ChatRequest): Record<string, unknown> };

    assert.deepEqual(inner.buildBody(req('MiniMax-M3'))['thinking'], { type: 'adaptive' });
    assert.deepEqual(inner.buildBody(req('MiniMax-M3', false))['thinking'], { type: 'disabled' });
  });
});
