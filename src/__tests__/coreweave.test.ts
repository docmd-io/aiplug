import { test } from 'node:test';
import assert from 'node:assert/strict';
import { AIPlug } from '../client.js';

test('CoreWeave and existing W&B configurations fetch the current model IDs', async (t) => {
  let ids = ['publisher/first', 'publisher/second'];
  t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
    assert.equal(url, 'https://api.inference.wandb.ai/v1/models');
    assert.equal(init.method, 'GET');
    assert.equal(new Headers(init.headers).get('Authorization'), 'Bearer test');
    return Response.json({ data: ids.map(id => ({ id })) });
  });

  const provider = AIPlug.describeProvider('coreweave');
  assert.equal(provider.displayName, 'CoreWeave Serverless Inference');
  assert.equal(provider.isAlias, false);
  for (const slug of ['coreweave', 'wandb', 'weights-and-biases']) {
    assert.equal(AIPlug.describeProvider(slug).envVar, 'WANDB_API_KEY');
    const models = await AIPlug.getDynamicModels(slug, 'test');
    assert.deepEqual(models.map(m => m.id), ids);
    assert.equal(models[0]?.transport, 'coreweave');
    assert.deepEqual(models[0]?.capabilities, provider.capabilities);
  }
  ids = ['publisher/new'];
  const refreshed = await AIPlug.getDynamicModels('coreweave', 'test');
  assert.deepEqual(refreshed.map(m => m.id), ids);
});
