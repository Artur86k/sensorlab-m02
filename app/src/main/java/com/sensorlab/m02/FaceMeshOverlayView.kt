package com.sensorlab.m02

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import kotlin.math.sqrt

class FaceMeshOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    var showMesh = true
    var showAxes = true
    var showBbox = true
    var showPnp = false
    var mirrorMode = false

    private var currentData: HeadPoseData? = null
    private var tappedLandmarkInfo: String? = null
    private var tappedScreenPos: Pair<Float, Float>? = null

    private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.GREEN
        style = Paint.Style.FILL
    }
    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(120, 0, 220, 0)
        strokeWidth = 1.44f
        style = Paint.Style.STROKE
    }
    private val bboxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.YELLOW
        strokeWidth = 2f
        style = Paint.Style.STROKE
    }
    private val axisXPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.RED
        strokeWidth = 4f
        style = Paint.Style.STROKE
    }
    private val axisYPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.GREEN
        strokeWidth = 4f
        style = Paint.Style.STROKE
    }
    private val axisZPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.BLUE
        strokeWidth = 4f
        style = Paint.Style.STROKE
    }
    private val infoPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 28f
    }
    private val infoBgPaint = Paint().apply {
        color = Color.argb(160, 0, 0, 0)
        style = Paint.Style.FILL
    }

    // Occlusion heatmap colors
    private fun visibilityColor(v: Float): Int = when {
        v > 0.8f -> Color.GREEN
        v > 0.5f -> Color.YELLOW
        else      -> Color.RED
    }

    fun update(data: HeadPoseData?) {
        currentData = data
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val data = currentData ?: return

        val landmarks = data.landmarks
        val imgW = data.imageWidth.toFloat()
        val imgH = data.imageHeight.toFloat()
        val vw = width.toFloat()
        val vh = height.toFloat()

        // Camera sensor is landscape; after 90° rotation the effective image is
        // imgH wide × imgW tall in display space.
        // PreviewView uses FILL_CENTER: scale = max(vw/imgH, vh/imgW), then crop edges.
        val scale     = maxOf(vw / imgH, vh / imgW)
        val dispW     = imgH * scale          // effective image width in screen pixels
        val dispH     = imgW * scale          // effective image height in screen pixels
        val offX      = (vw - dispW) * 0.5f  // negative when cropped (centre-aligned)
        val offY      = (vh - dispH) * 0.5f

        // mx() receives lm.y(); sy() receives lm.x().
        val mx: (Float) -> Float = if (mirrorMode)
            { ly -> ly * dispW + offX }
        else
            { ly -> (1f - ly) * dispW + offX }
        val scaleY: (Float) -> Float = { lx -> (1f - lx) * dispH + offY }

        if (showMesh) {
            drawMesh(canvas, landmarks, mx, scaleY)
        }

        if (showBbox) {
            drawBbox(canvas, landmarks, mx, scaleY)
        }

        if (showAxes) {
            drawAxes(canvas, data, mx, scaleY, vw, vh)
        }

        // Draw tapped landmark info
        tappedLandmarkInfo?.let { info ->
            tappedScreenPos?.let { (tx, ty) ->
                val textBounds = Rect()
                infoPaint.getTextBounds(info, 0, info.length, textBounds)
                val pad = 8f
                canvas.drawRect(
                    tx - pad, ty - textBounds.height() - pad * 2,
                    tx + textBounds.width() + pad, ty + pad,
                    infoBgPaint
                )
                canvas.drawText(info, tx, ty - pad, infoPaint)
            }
        }
    }

    private fun drawMesh(
        canvas: Canvas,
        landmarks: List<NormalizedLandmark>,
        mx: (Float) -> Float,
        sy: (Float) -> Float
    ) {
        // Draw all landmark dots with occlusion color
        // mx takes lm.y(), sy takes lm.x() — 90° rotation correction
        for (lm in landmarks) {
            val x = mx(lm.y())
            val y = sy(lm.x())
            val vis = lm.visibility().orElse(1f)
            dotPaint.color = visibilityColor(vis)
            canvas.drawCircle(x, y, 2.88f, dotPaint)
        }

        // Draw key face outline connections
        linePaint.color = Color.argb(100, 0, 200, 0)
        for ((i, j) in FACE_CONNECTIONS) {
            if (i >= landmarks.size || j >= landmarks.size) continue
            val lm1 = landmarks[i]; val lm2 = landmarks[j]
            canvas.drawLine(mx(lm1.y()), sy(lm1.x()), mx(lm2.y()), sy(lm2.x()), linePaint)
        }
    }

    private fun drawBbox(
        canvas: Canvas,
        landmarks: List<NormalizedLandmark>,
        mx: (Float) -> Float,
        sy: (Float) -> Float
    ) {
        var minX = Float.MAX_VALUE; var maxX = Float.MIN_VALUE
        var minY = Float.MAX_VALUE; var maxY = Float.MIN_VALUE
        for (lm in landmarks) {
            val x = mx(lm.y()); val y = sy(lm.x())
            if (x < minX) minX = x; if (x > maxX) maxX = x
            if (y < minY) minY = y; if (y > maxY) maxY = y
        }
        canvas.drawRect(minX, minY, maxX, maxY, bboxPaint)
    }

    private fun drawAxes(
        canvas: Canvas,
        data: HeadPoseData,
        mx: (Float) -> Float,
        sy: (Float) -> Float,
        viewW: Float,
        viewH: Float
    ) {
        val landmarks = data.landmarks
        if (landmarks.size <= 1) return

        val noseLm = landmarks[1]  // nose tip

        val imgW = data.imageWidth.toFloat()
        val imgH = data.imageHeight.toFloat()
        val intrinsics = HeadPoseProcessor.approximateIntrinsics(imgW.toInt(), imgH.toInt())
        val noseTip2D = Pair(noseLm.x() * imgW, noseLm.y() * imgH)

        val axisLines = HeadPoseProcessor.projectHeadAxes(data.R, data.t, noseTip2D, intrinsics)

        // axisLines: [x_img, y_img, x_img_end, y_img_end] in image pixels.
        // Apply same 90° correction: screen_x ← img_y/imgH,  screen_y ← img_x/imgW
        val paints = listOf(axisXPaint, axisYPaint, axisZPaint)
        axisLines.forEachIndexed { idx, line ->
            val x1 = mx(line[1] / imgH)
            val y1 = sy(line[0] / imgW)
            val x2 = mx(line[3] / imgH)
            val y2 = sy(line[2] / imgW)
            canvas.drawLine(x1, y1, x2, y2, paints[idx])
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (event.action != MotionEvent.ACTION_DOWN) return super.onTouchEvent(event)
        val data = currentData ?: return true
        val landmarks = data.landmarks
        val vw = width.toFloat(); val vh = height.toFloat()
        val tx = event.x; val ty = event.y

        val imgW = data.imageWidth.toFloat()
        val imgH = data.imageHeight.toFloat()
        val scale = maxOf(vw / imgH, vh / imgW)
        val dispW = imgH * scale;  val dispH = imgW * scale
        val offX  = (vw - dispW) * 0.5f;  val offY = (vh - dispH) * 0.5f

        // Find nearest landmark — same FILL_CENTER + 90° correction
        var bestIdx = -1; var bestDist = Float.MAX_VALUE
        for ((idx, lm) in landmarks.withIndex()) {
            val lx = if (mirrorMode) lm.y() * dispW + offX else (1f - lm.y()) * dispW + offX
            val ly = (1f - lm.x()) * dispH + offY
            val dist = sqrt((tx - lx) * (tx - lx) + (ty - ly) * (ty - ly))
            if (dist < bestDist) { bestDist = dist; bestIdx = idx }
        }

        if (bestIdx >= 0 && bestDist < 40f) {
            val lm = landmarks[bestIdx]
            val vis = lm.visibility().orElse(0f)
            tappedLandmarkInfo = "[idx:$bestIdx x:${"%.3f".format(lm.x())} y:${"%.3f".format(lm.y())} z:${"%.3f".format(lm.z())} vis:${"%.2f".format(vis)}]"
            tappedScreenPos = Pair(tx, ty)
        } else {
            tappedLandmarkInfo = null
            tappedScreenPos = null
        }
        invalidate()
        return true
    }

    companion object {
        // Key face mesh connection pairs (landmark index pairs)
        val FACE_CONNECTIONS = listOf(
            // Face oval
            10 to 338, 338 to 297, 297 to 332, 332 to 284, 284 to 251, 251 to 389, 389 to 356,
            356 to 454, 454 to 323, 323 to 361, 361 to 288, 288 to 397, 397 to 365, 365 to 379,
            379 to 378, 378 to 400, 400 to 377, 377 to 152, 152 to 148, 148 to 176, 176 to 149,
            149 to 150, 150 to 136, 136 to 172, 172 to 58, 58 to 132, 132 to 93, 93 to 234,
            234 to 127, 127 to 162, 162 to 21, 21 to 54, 54 to 103, 103 to 67, 67 to 109, 109 to 10,
            // Left eye
            33 to 7, 7 to 163, 163 to 144, 144 to 145, 145 to 153, 153 to 154, 154 to 155,
            155 to 133, 133 to 173, 173 to 157, 157 to 158, 158 to 159, 159 to 160, 160 to 161,
            161 to 246, 246 to 33,
            // Right eye
            362 to 382, 382 to 381, 381 to 380, 380 to 374, 374 to 373, 373 to 390, 390 to 249,
            249 to 263, 263 to 466, 466 to 388, 388 to 387, 387 to 386, 386 to 385, 385 to 384,
            384 to 398, 398 to 362,
            // Left eyebrow
            46 to 53, 53 to 52, 52 to 65, 65 to 55, 55 to 70, 70 to 63, 63 to 105, 105 to 66, 66 to 107,
            // Right eyebrow
            276 to 283, 283 to 282, 282 to 295, 295 to 285, 285 to 300, 300 to 293, 293 to 334, 334 to 296, 296 to 336,
            // Nose bridge
            168 to 6, 6 to 197, 197 to 195, 195 to 5, 5 to 4, 4 to 1,
            // Nose bottom
            1 to 19, 19 to 94, 94 to 2, 2 to 164, 164 to 0, 0 to 11,
            // Outer lips
            61 to 146, 146 to 91, 91 to 181, 181 to 84, 84 to 17, 17 to 314, 314 to 405,
            405 to 321, 321 to 375, 375 to 291, 291 to 409, 409 to 270, 270 to 269, 269 to 267,
            267 to 0, 0 to 37, 37 to 39, 39 to 40, 40 to 185, 185 to 61,
            // Inner lips
            78 to 191, 191 to 80, 80 to 81, 81 to 82, 82 to 13, 13 to 312, 312 to 311,
            311 to 310, 310 to 415, 415 to 308, 308 to 324, 324 to 318, 318 to 402,
            402 to 317, 317 to 14, 14 to 87, 87 to 178, 178 to 88, 88 to 95, 95 to 78
        )
    }
}
