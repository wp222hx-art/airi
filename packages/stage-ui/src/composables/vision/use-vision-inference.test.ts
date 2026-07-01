import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { reactive, toRefs } from 'vue'

const stream = vi.fn()
const getProviderInstance = vi.fn()

vi.mock('pinia', async () => {
  const actual = await vi.importActual<typeof import('pinia')>('pinia')
  return {
    ...actual,
    storeToRefs: (store: object) => toRefs(store as never),
  }
})

vi.mock('../../stores/llm', () => ({
  useLLM: () => ({
    stream,
  }),
}))

vi.mock('../../stores/providers', () => ({
  useProvidersStore: () => ({
    getProviderInstance,
  }),
}))

vi.mock('../../stores/modules/vision', () => ({
  useVisionStore: () => reactive({
    activeProvider: 'mock-provider',
    activeModel: 'mock-model',
    ollamaThinkingEnabled: false,
  }),
}))

vi.mock('./use-vision-workloads', () => ({
  getVisionWorkload: () => ({
    prompt: 'Interpret this frame',
  }),
}))

describe('useVisionInference', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    stream.mockReset()
    getProviderInstance.mockReset()
    getProviderInstance.mockResolvedValue({
      chat: vi.fn().mockReturnValue({
        apiKey: 'test-key',
        baseURL: 'https://example.com/v1/',
      }),
    })
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it('passes an abort signal to llmStore.stream', async () => {
    stream.mockImplementation(async (_model, _provider, _messages, options) => {
      expect(options?.abortSignal).toBeInstanceOf(AbortSignal)
      options?.onStreamEvent?.({ type: 'text-delta', text: 'Frame summary' })
    })

    const { useVisionInference } = await import('./use-vision-inference')
    const { runVisionInference } = useVisionInference()

    await expect(runVisionInference({
      imageDataUrl: 'data:image/png;base64,Zm9v',
      workloadId: 'screen:interpret',
    })).resolves.toBe('Frame summary')
  })

  it('aborts vision inference when the stream never settles', async () => {
    // NOTICE: must stay in sync with VISION_INFERENCE_TIMEOUT_MS in
    // use-vision-inference.ts. It was bumped from 15_000 to 60_000 in
    // 2c4ac66b ("chore(stage-ui): lint and timeout constraint") without
    // updating this test, so the fake timer never reached the timeout and the
    // test hung until vitest's default 5s testTimeout.
    const timeoutMs = 60_000
    stream.mockImplementation((_model, _provider, _messages, options) => new Promise((_, reject) => {
      options?.abortSignal?.addEventListener('abort', () => {
        reject(options.abortSignal?.reason)
      }, { once: true })
    }))

    const { useVisionInference } = await import('./use-vision-inference')
    const { runVisionInference } = useVisionInference()

    const result = runVisionInference({
      imageDataUrl: 'data:image/png;base64,Zm9v',
      workloadId: 'screen:interpret',
    })
    const expectation = expect(result).rejects.toThrow(`Vision inference timed out after ${timeoutMs}ms`)

    await vi.advanceTimersByTimeAsync(timeoutMs)

    await expectation
  })
})
