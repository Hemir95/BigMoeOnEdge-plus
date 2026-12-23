package com.bigmoe.onedge.core

import com.bigmoe.onedge.i18n.tr
import java.util.Locale

/**
 * The one-line summary shown under each answer in the NPU test build: where the prompt was READ (NPU or CPU, with the
 * engine's own evidence), how fast, and how fast the answer was WRITTEN. Built from EngineNativeBridge.nativeLastRunNpu,
 * i.e. the same RunSummary numbers as the "NPU prefill evidence" logcat line.
 *
 * "On the NPU" is claimed only when the scheduler really ran graph nodes on device memory (device_nodes > 0); having
 * asked for the NPU, or having opened HTP0 at load, is not evidence that a prompt was read there.
 */
object NpuRunNote {
    /** Starts every such note, so the bubble can show it as information and not in the error colour. */
    const val MARK = "\u23F1 "

    fun isRunNote(note: String?): Boolean = note != null && note.startsWith(MARK)

    /** Null when the engine reported nothing (no generation yet, an older native library, a test fake). */
    fun format(info: Map<String, String>): String? {
        if (info.isEmpty()) return null
        val requested = info["npu_requested"] == "1"
        val nPrompt = info["n_prompt"]?.toIntOrNull() ?: 0
        val devTokens = info["device_tokens"]?.toIntOrNull() ?: 0
        val devNodes = info["device_nodes"]?.toLongOrNull() ?: 0L
        val prefillS = info["prefill_seconds"]?.toDoubleOrNull() ?: 0.0
        val writeTps = info["tokens_per_second"]?.toDoubleOrNull() ?: 0.0
        val readTps = if (nPrompt > 0 && prefillS > 0.0) nPrompt / prefillS else 0.0
        val read = String.format(Locale.US, "%.1f", readTps)
        val write = String.format(Locale.US, "%.1f", writeTps)
        val seconds = String.format(Locale.US, "%.1f", prefillS)
        val body = when {
            requested && devTokens > 0 && devNodes > 0L ->
                tr("Read: NPU, {0} of {1} prompt tokens on Hexagon HTP ({2} graph nodes), {3} tok/s in {4} s", devTokens, nPrompt, devNodes, read, seconds)
            requested && devTokens > 0 ->
                tr("Read: CPU. NPU was on and {0} tokens were sent to it, but no graph node ran on HTP. {1} prompt tokens, {2} tok/s in {3} s", devTokens, nPrompt, read, seconds)
            requested ->
                tr("Read: CPU. NPU is on but was not used for this prompt (too short, or already in memory). {0} prompt tokens, {1} tok/s in {2} s", nPrompt, read, seconds)
            else ->
                tr("Read: CPU (NPU off), {0} prompt tokens, {1} tok/s in {2} s", nPrompt, read, seconds)
        }
        return MARK + body + " \u00B7 " + tr("Write: CPU, {0} tok/s", write)
    }
}
