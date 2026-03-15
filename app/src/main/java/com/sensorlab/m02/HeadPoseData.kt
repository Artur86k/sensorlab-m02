package com.sensorlab.m02

import com.google.mediapipe.tasks.components.containers.NormalizedLandmark

data class HeadPoseData(
    val R: FloatArray,              // 9-element row-major 3x3 rotation matrix
    val t: FloatArray,              // 3-element translation vector [tx, ty, tz] in mm
    val eulerDeg: Triple<Float, Float, Float>,  // pitch, yaw, roll in degrees
    val landmarks: List<NormalizedLandmark>,    // all 478 landmarks
    val faceConfidence: Float,
    val imageWidth: Int,
    val imageHeight: Int
) {
    override fun equals(other: Any?) = other is HeadPoseData && R.contentEquals(other.R)
    override fun hashCode() = R.contentHashCode()
}
