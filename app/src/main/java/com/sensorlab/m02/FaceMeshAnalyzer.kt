package com.sensorlab.m02

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult

class FaceMeshAnalyzer(
    private val context: Context,
    private val onResult: (HeadPoseData) -> Unit,
    private val onNoFace: () -> Unit,
    private val onError: (String) -> Unit
) : ImageAnalysis.Analyzer {

    private var faceLandmarker: FaceLandmarker? = null
    private var imageWidth = 640
    private var imageHeight = 480

    init {
        setupFaceLandmarker()
    }

    private fun setupFaceLandmarker() {
        try {
            val baseOptions = BaseOptions.builder()
                .setModelAssetPath("face_landmarker.task")
                .setDelegate(Delegate.GPU)
                .build()

            val options = FaceLandmarker.FaceLandmarkerOptions.builder()
                .setBaseOptions(baseOptions)
                .setNumFaces(1)
                .setMinFaceDetectionConfidence(0.5f)
                .setMinFacePresenceConfidence(0.5f)
                .setMinTrackingConfidence(0.5f)
                .setOutputFaceBlendshapes(false)
                .setOutputFacialTransformationMatrixes(false)
                .setRunningMode(RunningMode.LIVE_STREAM)
                .setResultListener(::onFaceLandmarkerResult)
                .setErrorListener { e -> onError(e.message ?: "Unknown error") }
                .build()

            faceLandmarker = FaceLandmarker.createFromOptions(context, options)
        } catch (e: Exception) {
            // GPU delegate failed — retry with CPU
            try {
                val baseOptions = BaseOptions.builder()
                    .setModelAssetPath("face_landmarker.task")
                    .setDelegate(Delegate.CPU)
                    .build()

                val options = FaceLandmarker.FaceLandmarkerOptions.builder()
                    .setBaseOptions(baseOptions)
                    .setNumFaces(1)
                    .setMinFaceDetectionConfidence(0.5f)
                    .setMinFacePresenceConfidence(0.5f)
                    .setMinTrackingConfidence(0.5f)
                    .setOutputFaceBlendshapes(false)
                    .setOutputFacialTransformationMatrixes(false)
                    .setRunningMode(RunningMode.LIVE_STREAM)
                    .setResultListener(::onFaceLandmarkerResult)
                    .setErrorListener { err -> onError(err.message ?: "Unknown error") }
                    .build()

                faceLandmarker = FaceLandmarker.createFromOptions(context, options)
                Log.w("FaceMeshAnalyzer", "GPU delegate failed, using CPU: ${e.message}")
            } catch (e2: Exception) {
                onError("Failed to init FaceLandmarker: ${e2.message}")
            }
        }
    }

    override fun analyze(imageProxy: ImageProxy) {
        imageWidth = imageProxy.width
        imageHeight = imageProxy.height

        val bitmap = imageProxy.toBitmap()
        val mpImage = BitmapImageBuilder(bitmap).build()

        // LIVE_STREAM mode is non-blocking; result arrives via callback
        faceLandmarker?.detectAsync(mpImage, imageProxy.imageInfo.timestamp)

        imageProxy.close()  // must close or camera pipeline stalls
    }

    private fun onFaceLandmarkerResult(result: FaceLandmarkerResult, input: MPImage) {
        if (result.faceLandmarks().isEmpty()) {
            onNoFace()
            return
        }

        val landmarks = result.faceLandmarks().first()

        // Derive head pose from the 3D landmark geometry (no transformation matrix API needed)
        val (R, t) = HeadPoseProcessor.estimatePoseFromLandmarks(landmarks, imageWidth, imageHeight)

        val euler = HeadPoseProcessor.rotationToEuler(R)
        val confidence = landmarks.firstOrNull()?.visibility()?.orElse(0f) ?: 0f

        val data = HeadPoseData(
            R = R,
            t = t,
            eulerDeg = euler,
            landmarks = landmarks,
            faceConfidence = confidence,
            imageWidth = imageWidth,
            imageHeight = imageHeight
        )
        onResult(data)
    }

    fun close() {
        faceLandmarker?.close()
        faceLandmarker = null
    }
}
