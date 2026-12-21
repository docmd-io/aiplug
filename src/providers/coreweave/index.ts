// @aiplug:keep
import { describeProvider } from '../../introspect.js';
import type { ModelInfo, TransportMetadata } from '../../types.js';
import { OpenAICompatibleTransport } from '../openai-compatible/index.js';

export class CoreweaveTransport extends OpenAICompatibleTransport {
  override capabilities(): TransportMetadata {
    const { slug, capabilities, defaultBaseURL } = describeProvider('coreweave');
    return { ...super.capabilities(), name: slug, capabilities, defaultBaseURL: defaultBaseURL! };
  }

  override async models(signal?: AbortSignal): Promise<ModelInfo[]> {
    const models = await super.models(signal);
    const { name, capabilities } = this.capabilities();
    return models.map(({ id }) => ({ id, transport: name, capabilities: [...capabilities] }));
  }
}
