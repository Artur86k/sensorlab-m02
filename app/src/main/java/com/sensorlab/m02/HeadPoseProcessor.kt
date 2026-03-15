package com.sensorlab.m02

import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import kotlin.math.*

/**
 * Derives head pose (R, t) directly from MediaPipe 3D landmarks.
 * No dependency on facialTransformationMatrixes() whose API differs across tasks-vision versions.
 *
 * Strategy: build an orthonormal face frame from three stable vectors
 *   right  = normalised( rightEye - leftEye )
 *   up     = normalised( eyeMid   - chin    )
 *   fwd    = right × up   (points out of face toward camera)
 * R is the matrix [right | up | fwd]ᵀ (maps world→camera convention).
 * t is estimated from the nose-tip 2D position + assumed depth.
 */
object HeadPoseProcessor {

    // 3D reference face model points (in mm), nose tip at origin
    private val MODEL_POINTS_3D = arrayOf(
        floatArrayOf(0f, 0f, 0f),           // Nose tip (index 1)
        floatArrayOf(0f, -63.6f, -12.5f),   // Chin (index 152)
        floatArrayOf(-43.3f, 32.7f, -26f),  // Left eye outer corner (index 33)
        floatArrayOf(43.3f, 32.7f, -26f),   // Right eye outer corner (index 263)
        floatArrayOf(-28.9f, -28.9f, -24.1f), // Left mouth corner (index 61)
        floatArrayOf(28.9f, -28.9f, -24.1f)   // Right mouth corner (index 291)
    )

    private val MODEL_LANDMARK_INDICES = intArrayOf(1, 152, 33, 263, 61, 291)

    data class CameraIntrinsics(val fx: Float, val fy: Float, val cx: Float, val cy: Float)

    /** Approximate camera intrinsics assuming 60° horizontal FoV. */
    fun approximateIntrinsics(width: Int, height: Int): CameraIntrinsics {
        val fx = (width / (2.0 * tan(Math.toRadians(30.0)))).toFloat()
        return CameraIntrinsics(fx, fx, width / 2f, height / 2f)
    }

    /**
     * Extract R (3x3, row-major) and t (3-element) from MediaPipe's column-major 4x4 matrix.
     * Layout: col0=[m00,m10,m20,m30], col1=[m01,m11,m21,m31], ...
     * Index: [col*4 + row]
     */
    fun extractRotation3x3(m4x4: FloatArray): FloatArray {
        return floatArrayOf(
            m4x4[0], m4x4[4], m4x4[8],
            m4x4[1], m4x4[5], m4x4[9],
            m4x4[2], m4x4[6], m4x4[10]
        )
    }

    fun extractTranslation(m4x4: FloatArray): FloatArray {
        return floatArrayOf(m4x4[12], m4x4[13], m4x4[14])
    }

    /**
     * Convert rotation matrix to Euler angles (pitch, yaw, roll) in degrees.
     * Assumes R is row-major 3x3: [r00,r01,r02, r10,r11,r12, r20,r21,r22]
     */
    fun rotationToEuler(R: FloatArray): Triple<Float, Float, Float> {
        val sy = sqrt((R[0] * R[0] + R[3] * R[3]).toDouble())
        val singular = sy < 1e-6
        val pitch: Double
        val yaw: Double
        val roll: Double
        if (!singular) {
            pitch = atan2(R[7].toDouble(), R[8].toDouble())
            yaw   = atan2(-R[6].toDouble(), sy)
            roll  = atan2(R[3].toDouble(), R[0].toDouble())
        } else {
            pitch = atan2(-R[5].toDouble(), R[4].toDouble())
            yaw   = atan2(-R[6].toDouble(), sy)
            roll  = 0.0
        }
        return Triple(
            Math.toDegrees(pitch).toFloat(),
            Math.toDegrees(yaw).toFloat(),
            Math.toDegrees(roll).toFloat()
        )
    }

    /**
     * Project a 3D point to 2D image coordinates using intrinsics.
     * point3D is in [X, Y, Z] camera frame (mm).
     */
    fun project(point3D: FloatArray, intrinsics: CameraIntrinsics): Pair<Float, Float> {
        if (point3D[2] == 0f) return Pair(intrinsics.cx, intrinsics.cy)
        val x = intrinsics.fx * point3D[0] / point3D[2] + intrinsics.cx
        val y = intrinsics.fy * point3D[1] / point3D[2] + intrinsics.cy
        return Pair(x, y)
    }

    /**
     * Project the three head axes (X=red, Y=green, Z=blue) from the nose tip to 2D.
     * Returns list of [tipX, tipY, endX, endY] for each axis.
     */
    fun projectHeadAxes(
        R: FloatArray, t: FloatArray,
        noseTip2D: Pair<Float, Float>,
        intrinsics: CameraIntrinsics,
        axisLengthMm: Float = 30f
    ): List<FloatArray> {
        val axes = arrayOf(
            floatArrayOf(axisLengthMm, 0f, 0f),   // X axis
            floatArrayOf(0f, axisLengthMm, 0f),   // Y axis
            floatArrayOf(0f, 0f, -axisLengthMm)   // Z axis (toward camera)
        )
        return axes.map { axis ->
            // Transform axis endpoint: R * axis + t
            val p = floatArrayOf(
                R[0]*axis[0] + R[1]*axis[1] + R[2]*axis[2] + t[0],
                R[3]*axis[0] + R[4]*axis[1] + R[5]*axis[2] + t[1],
                R[6]*axis[0] + R[7]*axis[1] + R[8]*axis[2] + t[2]
            )
            val (ex, ey) = project(p, intrinsics)
            floatArrayOf(noseTip2D.first, noseTip2D.second, ex, ey)
        }
    }

    /**
     * Estimate head pose from the 3D landmark geometry.
     *
     * Builds an orthonormal face frame using three landmarks:
     *   - left eye outer (33) and right eye outer (263) → right axis
     *   - eye midpoint and chin (152) → up axis
     *   - cross product → forward axis (toward camera)
     *
     * Translation is estimated from the nose-tip (1) 2D position + eye-span depth heuristic.
     *
     * Returns Pair(R: FloatArray[9] row-major, t: FloatArray[3] in mm).
     */
    fun estimatePoseFromLandmarks(
        landmarks: List<NormalizedLandmark>,
        imageWidth: Int,
        imageHeight: Int
    ): Pair<FloatArray, FloatArray> {
        val identity = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)
        if (landmarks.size < 478) return Pair(identity, floatArrayOf(0f, 0f, 500f))

        val intrinsics = approximateIntrinsics(imageWidth, imageHeight)

        // Key landmarks (normalized coords, z is depth normalized by head width)
        val lEye  = landmarks[33]   // left eye outer
        val rEye  = landmarks[263]  // right eye outer
        val nose  = landmarks[1]    // nose tip
        val chin  = landmarks[152]  // chin

        // Right vector: left→right eye (in image x-y plane + z)
        var rx = rEye.x() - lEye.x()
        var ry = rEye.y() - lEye.y()
        var rz = rEye.z() - lEye.z()
        val rLen = sqrt((rx*rx + ry*ry + rz*rz).toDouble()).toFloat().coerceAtLeast(1e-6f)
        rx /= rLen; ry /= rLen; rz /= rLen

        // Eye midpoint → chin gives the down vector; negate for up
        val eyeMidX = (lEye.x() + rEye.x()) * 0.5f
        val eyeMidY = (lEye.y() + rEye.y()) * 0.5f
        val eyeMidZ = (lEye.z() + rEye.z()) * 0.5f
        var ux = eyeMidX - chin.x()
        var uy = eyeMidY - chin.y()
        var uz = eyeMidZ - chin.z()
        val uLen = sqrt((ux*ux + uy*uy + uz*uz).toDouble()).toFloat().coerceAtLeast(1e-6f)
        ux /= uLen; uy /= uLen; uz /= uLen

        // Forward = right × up (should point out of face, toward camera)
        var fx = ry*uz - rz*uy
        var fy = rz*ux - rx*uz
        var fz = rx*uy - ry*ux
        val fLen = sqrt((fx*fx + fy*fy + fz*fz).toDouble()).toFloat().coerceAtLeast(1e-6f)
        fx /= fLen; fy /= fLen; fz /= fLen

        // Re-orthogonalize up = fwd × right
        ux = fy*rz - fz*ry; uy = fz*rx - fx*rz; uz = fx*ry - fy*rx

        // R row-major: rows are [right, up, fwd] axes
        val R = floatArrayOf(rx, ry, rz, ux, uy, uz, fx, fy, fz)

        // Estimate depth from eye span (inter-ocular distance ≈ 63mm in real world)
        val eyeSpanPx = sqrt(
            ((rEye.x() - lEye.x()) * imageWidth).let { it * it } +
            ((rEye.y() - lEye.y()) * imageHeight).let { it * it }.toDouble()
        ).toFloat().coerceAtLeast(1f)
        val INTER_OCULAR_MM = 63f
        val tz = intrinsics.fx * INTER_OCULAR_MM / eyeSpanPx

        // Translation: nose tip back-projected at estimated depth
        val tx = (nose.x() * imageWidth  - intrinsics.cx) * tz / intrinsics.fx
        val ty = (nose.y() * imageHeight - intrinsics.cy) * tz / intrinsics.fy
        val t = floatArrayOf(tx, ty, tz)

        return Pair(R, t)
    }
}
