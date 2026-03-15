package com.sensorlab.m02

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedWriter
import java.io.File
import java.io.FileWriter
import java.util.concurrent.atomic.AtomicBoolean

class RecordingManager(private val context: Context) {

    private var writer: BufferedWriter? = null
    val isRecording = AtomicBoolean(false)

    fun startRecording(): String {
        val dir = context.getExternalFilesDir(null) ?: context.filesDir
        val file = File(dir, "m02_recording_${System.currentTimeMillis()}.ndjson")
        writer = BufferedWriter(FileWriter(file))
        isRecording.set(true)
        return file.absolutePath
    }

    fun stopRecording() {
        isRecording.set(false)
        writer?.flush()
        writer?.close()
        writer = null
    }

    fun record(data: HeadPoseData) {
        if (!isRecording.get()) return
        try {
            val landmarks478 = JSONArray()
            for (lm in data.landmarks) {
                landmarks478.put(JSONArray(listOf(lm.x(), lm.y(), lm.z())))
            }

            val rRows = JSONArray()
            for (row in 0 until 3) {
                rRows.put(JSONArray(listOf(data.R[row*3], data.R[row*3+1], data.R[row*3+2])))
            }

            val obj = JSONObject().apply {
                put("ts", System.currentTimeMillis())
                put("module", "M02")
                put("landmarks_478", landmarks478)
                put("R_3x3", rRows)
                put("t_mm", JSONArray(data.t.map { it }))
                put("euler_deg", JSONObject().apply {
                    put("pitch", data.eulerDeg.first)
                    put("yaw",   data.eulerDeg.second)
                    put("roll",  data.eulerDeg.third)
                })
                put("face_confidence", data.faceConfidence)
                put("image_size", JSONArray(listOf(data.imageWidth, data.imageHeight)))
            }
            writer?.write(obj.toString())
            writer?.newLine()
        } catch (e: Exception) {
            e.printStackTrace()
        }
    }
}
