package com.sensorlab.m02

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.View
import kotlin.math.abs

/**
 * Small sparkline chart displaying the last N frames of pitch/yaw/roll.
 * Also reports RMS noise for each angle.
 */
class SparklineView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private val maxSamples = 100
    private val pitchHistory = ArrayDeque<Float>(maxSamples)
    private val yawHistory   = ArrayDeque<Float>(maxSamples)
    private val rollHistory  = ArrayDeque<Float>(maxSamples)

    private val pitchPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.RED;   strokeWidth = 2f; style = Paint.Style.STROKE }
    private val yawPaint   = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.GREEN; strokeWidth = 2f; style = Paint.Style.STROKE }
    private val rollPaint  = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.BLUE;  strokeWidth = 2f; style = Paint.Style.STROKE }
    private val bgPaint    = Paint().apply { color = Color.argb(180, 10, 10, 20) }
    private val textPaint  = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; textSize = 22f }

    fun addSample(pitch: Float, yaw: Float, roll: Float) {
        fun addTo(dq: ArrayDeque<Float>, v: Float) {
            if (dq.size >= maxSamples) dq.removeFirst()
            dq.addLast(v)
        }
        addTo(pitchHistory, pitch); addTo(yawHistory, yaw); addTo(rollHistory, roll)
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        canvas.drawRect(0f, 0f, width.toFloat(), height.toFloat(), bgPaint)
        if (pitchHistory.isEmpty()) return

        val chartH = height * 0.7f
        val chartTop = 0f
        val chartBot = chartTop + chartH
        val chartW = width.toFloat()

        // Draw each series — normalize to ±45° range
        fun drawSeries(history: ArrayDeque<Float>, paint: Paint) {
            if (history.size < 2) return
            val path = Path()
            history.forEachIndexed { i, v ->
                val x = i.toFloat() / (maxSamples - 1) * chartW
                val y = chartBot - (v + 45f) / 90f * chartH
                if (i == 0) path.moveTo(x, y) else path.lineTo(x, y)
            }
            canvas.drawPath(path, paint)
        }
        drawSeries(pitchHistory, pitchPaint)
        drawSeries(yawHistory, yawPaint)
        drawSeries(rollHistory, rollPaint)

        // RMS noise labels
        fun rms(dq: ArrayDeque<Float>): Float {
            if (dq.size < 2) return 0f
            val mean = dq.average().toFloat()
            return kotlin.math.sqrt(dq.map { (it - mean) * (it - mean) }.average().toFloat())
        }
        val py = height * 0.78f
        canvas.drawText("P±${"%.1f".format(rms(pitchHistory))}°", 4f, py, pitchPaint.apply { style = Paint.Style.FILL })
        canvas.drawText("Y±${"%.1f".format(rms(yawHistory))}°",   chartW/3 + 4f, py, yawPaint.apply { style = Paint.Style.FILL })
        canvas.drawText("R±${"%.1f".format(rms(rollHistory))}°",  chartW*2/3 + 4f, py, rollPaint.apply { style = Paint.Style.FILL })
    }
}
