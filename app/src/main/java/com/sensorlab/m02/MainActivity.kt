package com.sensorlab.m02

import android.Manifest
import android.content.pm.PackageManager
import android.hardware.camera2.CameraCharacteristics
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Size
import android.view.View
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.sensorlab.m02.databinding.ActivityMainBinding
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.sqrt

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var cameraExecutor: ExecutorService
    private lateinit var recordingManager: RecordingManager
    private var faceMeshAnalyzer: FaceMeshAnalyzer? = null

    private val uiHandler = Handler(Looper.getMainLooper())

    private var frozen = false
    private var lastData: HeadPoseData? = null

    // FPS tracking
    private var frameCount = 0
    private var lastFpsTime = 0L

    // Frame timing (ms)
    private var lastFrameTime = 0L

    @androidx.camera.camera2.interop.ExperimentalCamera2Interop
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        cameraExecutor = Executors.newSingleThreadExecutor()
        recordingManager = RecordingManager(this)

        setupToggleButtons()
        setupActionButtons()

        if (hasCameraPermission()) {
            startCamera()
        } else {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), REQUEST_CAMERA)
        }
    }

    private fun hasCameraPermission() =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    @androidx.camera.camera2.interop.ExperimentalCamera2Interop
    override fun onRequestPermissionsResult(req: Int, perms: Array<out String>, grants: IntArray) {
        super.onRequestPermissionsResult(req, perms, grants)
        if (req == REQUEST_CAMERA && grants.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            binding.tvStatus.text = "Camera permission denied"
        }
    }

    @androidx.camera.camera2.interop.ExperimentalCamera2Interop
    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder()
                .setTargetResolution(Size(640, 480))
                .build()
                .also { it.setSurfaceProvider(binding.previewView.surfaceProvider) }

            faceMeshAnalyzer = FaceMeshAnalyzer(
                context = this,
                onResult = { data -> handleResult(data) },
                onNoFace = { handleNoFace() },
                onError  = { msg -> uiHandler.post { binding.tvStatus.text = "Error: $msg" } }
            )

            val imageAnalysis = ImageAnalysis.Builder()
                .setTargetResolution(Size(640, 480))
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
                .also { it.setAnalyzer(cameraExecutor, faceMeshAnalyzer!!) }

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this, widestFrontCamera(), preview, imageAnalysis
                )
                binding.tvStatus.text = "Initializing face detection..."
            } catch (e: Exception) {
                binding.tvStatus.text = "Camera bind failed: ${e.message}"
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun handleResult(data: HeadPoseData) {
        if (frozen) return

        lastData = data
        recordingManager.record(data)

        // FPS tracking
        frameCount++
        val now = System.currentTimeMillis()
        if (now - lastFpsTime >= 500) {
            val fps = frameCount * 1000f / (now - lastFpsTime).coerceAtLeast(1)
            lastFpsTime = now
            frameCount = 0

            val (pitch, yaw, roll) = data.eulerDeg
            val tDist = sqrt(data.t[0]*data.t[0] + data.t[1]*data.t[1] + data.t[2]*data.t[2])
            val distColor = if (tDist in 300f..700f) "#00FF88" else "#FFAA00"

            uiHandler.post {
                binding.tvPitch.text  = "Pitch: ${"%.1f".format(pitch)}°"
                binding.tvYaw.text    = "Yaw:   ${"%.1f".format(yaw)}°"
                binding.tvRoll.text   = "Roll:  ${"%.1f".format(roll)}°"
                binding.tvTranslation.text = "tx:${"%.0f".format(data.t[0])}  ty:${"%.0f".format(data.t[1])}  tz:${"%.0f".format(data.t[2])} mm"
                binding.tvDistance.text = "|t|: ${"%.0f".format(tDist)} mm"
                binding.tvDistance.setTextColor(android.graphics.Color.parseColor(distColor))
                binding.tvConfidence.text = "Conf: ${"%.2f".format(data.faceConfidence)}"
                binding.tvFps.text = "FPS: ${"%.0f".format(fps)}"
                binding.tvLandmarks.text = "Landmarks: ${data.landmarks.size}/478"
                binding.tvStatus.text = ""
                binding.overlayView.update(data)
                binding.sparklineView.addSample(pitch, yaw, roll)
            }
        }
    }

    private fun handleNoFace() {
        uiHandler.post {
            binding.tvStatus.text = "No face detected"
            binding.overlayView.update(null)
        }
    }

    private fun setupToggleButtons() {
        binding.toggleMesh.setOnCheckedChangeListener { _, checked ->
            binding.overlayView.showMesh = checked
            binding.overlayView.invalidate()
        }
        binding.toggleAxes.setOnCheckedChangeListener { _, checked ->
            binding.overlayView.showAxes = checked
            binding.overlayView.invalidate()
        }
        binding.toggleBbox.setOnCheckedChangeListener { _, checked ->
            binding.overlayView.showBbox = checked
            binding.overlayView.invalidate()
        }
        binding.togglePnp.setOnCheckedChangeListener { _, checked ->
            binding.overlayView.showPnp = checked
        }
        binding.toggleMirror.setOnCheckedChangeListener { _, checked ->
            binding.overlayView.mirrorMode = checked
            binding.overlayView.invalidate()
        }
    }

    private fun setupActionButtons() {
        binding.btnRecord.setOnClickListener {
            if (recordingManager.isRecording.get()) {
                recordingManager.stopRecording()
                binding.btnRecord.text = "▶ Record"
            } else {
                val path = recordingManager.startRecording()
                binding.btnRecord.text = "⏹ Stop"
                Toast.makeText(this, "Recording to:\n$path", Toast.LENGTH_LONG).show()
            }
        }

        binding.btnFreeze.setOnClickListener {
            frozen = !frozen
            binding.btnFreeze.text = if (frozen) "▶ Resume" else "Freeze"
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        faceMeshAnalyzer?.close()
        cameraExecutor.shutdown()
        if (recordingManager.isRecording.get()) recordingManager.stopRecording()
    }

    /** Selects the front camera with the smallest focal length (widest FOV). */
    @androidx.camera.camera2.interop.ExperimentalCamera2Interop
    private fun widestFrontCamera(): CameraSelector =
        CameraSelector.Builder()
            .requireLensFacing(CameraSelector.LENS_FACING_FRONT)
            .addCameraFilter { cameras ->
                cameras.minByOrNull { cam ->
                    Camera2CameraInfo.from(cam)
                        .getCameraCharacteristic(
                            CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS
                        )?.minOrNull() ?: Float.MAX_VALUE
                }?.let { listOf(it) } ?: cameras
            }
            .build()

    companion object {
        private const val REQUEST_CAMERA = 10
    }
}
