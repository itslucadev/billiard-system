import sys

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtMultimedia import QMediaPlayer
from PyQt6.QtMultimediaWidgets import QVideoWidget
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)


class MainMenuWidget(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.init_ui()

    def init_ui(self):
        self.setStyleSheet("background-color: black;")

        layout = QVBoxLayout()

        title = QLabel("The Billiard System")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet(
            "font-size: 24px; font-weight: bold; margin: 20px; color: white;"
        )

        button_style = """
            QPushButton {
                background-color: #333333;
                color: white;
                border: 2px solid white;
                border-radius: 5px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #555555;
            }
            QPushButton:pressed {
                background-color: #222222;
            }
        """

        self.start_button = QPushButton("Start")
        self.calibrate_button = QPushButton("Calibrate Camera")
        self.quit_button = QPushButton("Quit")

        self.start_button.setFixedHeight(40)
        self.start_button.setFixedWidth(360)
        self.calibrate_button.setFixedHeight(40)
        self.calibrate_button.setFixedWidth(360)
        self.quit_button.setFixedHeight(40)
        self.quit_button.setFixedWidth(360)

        self.start_button.setStyleSheet(button_style)
        self.calibrate_button.setStyleSheet(button_style)
        self.quit_button.setStyleSheet(button_style)

        layout.addWidget(title)
        layout.addStretch()
        layout.addWidget(self.start_button, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.calibrate_button, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.quit_button, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addStretch()

        self.setLayout(layout)

        self.start_button.clicked.connect(self.on_start_clicked)
        self.calibrate_button.clicked.connect(self.on_calibrate_clicked)
        self.quit_button.clicked.connect(self.main_window.close)

    def on_start_clicked(self):
        self.main_window.switch_to_video_screen()

    def on_calibrate_clicked(self):
        print("Calibrate Camera button clicked - functionality to be implemented")


class VideoProcessingWidget(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.current_file = ""

        # Setup media player for video preview (input)
        self.media_player = QMediaPlayer()
        self.video_widget = QVideoWidget()
        self.media_player.setVideoOutput(self.video_widget)

        # Setup media player for output
        self.output_media_player = QMediaPlayer()
        self.output_video_widget = QVideoWidget()
        self.output_media_player.setVideoOutput(self.output_video_widget)

        self.init_ui()

    def init_ui(self):
        self.setStyleSheet("background-color: black;")

        main_layout = QVBoxLayout()

        # Top half - Video areas
        video_layout = QHBoxLayout()

        # Left video area (input)
        input_frame = QFrame()
        input_frame.setFixedHeight(240)
        input_layout = QVBoxLayout()

        # Text label for when no video is selected
        self.input_label = QLabel("Video/Stream")
        self.input_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.input_label.setStyleSheet(
            "color: white; font-size: 16px; font-weight: bold;"
        )

        # Add video widget for preview (hidden initially)
        self.video_widget.setStyleSheet("background-color: #000000;")
        self.video_widget.hide()

        input_layout.addWidget(self.input_label)
        input_layout.addWidget(self.video_widget)
        input_frame.setLayout(input_layout)

        # Right video area (output)
        output_frame = QFrame()
        output_frame.setFixedHeight(240)
        output_layout = QVBoxLayout()

        # Text label for when no video is selected
        self.output_label = QLabel("Output")
        self.output_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.output_label.setStyleSheet(
            "color: white; font-size: 16px; font-weight: bold;"
        )

        # Add output video widget (hidden initially)
        self.output_video_widget.setStyleSheet("background-color: #000000;")
        self.output_video_widget.hide()

        output_layout.addWidget(self.output_label)
        output_layout.addWidget(self.output_video_widget)
        output_frame.setLayout(output_layout)

        video_layout.addWidget(input_frame)
        video_layout.addWidget(output_frame)

        # Bottom half - Controls
        controls_layout = QVBoxLayout()

        # File input control
        file_layout = QHBoxLayout()
        file_label = QLabel("Input:")
        file_label.setStyleSheet("color: white; font-size: 14px;")

        self.file_input = QLabel("No file selected")
        self.file_input.setStyleSheet(
            "color: white; background-color: #333333; padding: 5px; border: 1px solid white;"
        )
        self.file_input.setMinimumHeight(30)

        self.browse_button = QPushButton("Browse")
        self.browse_button.setStyleSheet(self.get_button_style())
        self.browse_button.setFixedWidth(80)
        self.browse_button.clicked.connect(self.browse_file)

        file_layout.addWidget(file_label)
        file_layout.addWidget(self.file_input)
        file_layout.addWidget(self.browse_button)

        # Start/Stop button
        self.start_stop_button = QPushButton("START/STOP")
        self.start_stop_button.setStyleSheet(self.get_button_style())
        self.start_stop_button.setFixedHeight(40)
        self.start_stop_button.clicked.connect(self.on_start_stop_clicked)

        # Checkboxes
        checkbox_layout = QHBoxLayout()

        self.show_trajectories_cb = QCheckBox("Show Trajectories")
        self.show_trajectories_cb.setStyleSheet("color: white; font-size: 14px;")

        self.mark_balls_cb = QCheckBox("Mark Balls")
        self.mark_balls_cb.setStyleSheet("color: white; font-size: 14px;")

        checkbox_layout.addWidget(self.show_trajectories_cb)
        checkbox_layout.addWidget(self.mark_balls_cb)
        checkbox_layout.addStretch()

        # Back button
        self.back_button = QPushButton("Back to Menu")
        self.back_button.setStyleSheet(self.get_button_style())
        self.back_button.setFixedHeight(30)
        self.back_button.clicked.connect(self.main_window.switch_to_main_menu)

        controls_layout.addLayout(file_layout)
        controls_layout.addWidget(
            self.start_stop_button, alignment=Qt.AlignmentFlag.AlignCenter
        )
        controls_layout.addLayout(checkbox_layout)
        controls_layout.addWidget(
            self.back_button, alignment=Qt.AlignmentFlag.AlignCenter
        )

        main_layout.addLayout(video_layout)
        main_layout.addLayout(controls_layout)

        self.setLayout(main_layout)

    def get_button_style(self):
        return """
            QPushButton {
                background-color: #333333;
                color: white;
                border: 2px solid white;
                border-radius: 5px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #555555;
            }
            QPushButton:pressed {
                background-color: #222222;
            }
        """

    def browse_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Video File", "", "Video Files (*.mp4 *.avi *.mov *.mkv *.wmv)"
        )
        if file_path:
            self.current_file = file_path
            self.file_input.setText(file_path.split("/")[-1])

            # Load video and show first frame in input
            self.media_player.setSource(QUrl.fromLocalFile(file_path))
            self.media_player.play()
            self.media_player.pause()

            # Load same video in output
            self.output_media_player.setSource(QUrl.fromLocalFile(file_path))
            self.output_media_player.play()
            self.output_media_player.pause()

            # Show video widgets and hide text labels
            self.input_label.hide()
            self.video_widget.show()
            self.output_label.hide()
            self.output_video_widget.show()

    def on_start_stop_clicked(self):
        print("Start/Stop button clicked - functionality to be implemented")
        print(f"Current file: {self.current_file}")
        print(f"Show trajectories: {self.show_trajectories_cb.isChecked()}")
        print(f"Mark balls: {self.mark_balls_cb.isChecked()}")


class BilliardSystemGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle("The Billiard System")
        self.setFixedSize(720, 480)
        self.setStyleSheet("background-color: black;")

        self.stacked_widget = QStackedWidget()
        self.stacked_widget.setStyleSheet("background-color: black;")
        self.setCentralWidget(self.stacked_widget)

        self.main_menu = MainMenuWidget(self)
        self.video_screen = VideoProcessingWidget(self)

        self.stacked_widget.addWidget(self.main_menu)
        self.stacked_widget.addWidget(self.video_screen)

        self.stacked_widget.setCurrentWidget(self.main_menu)

    def switch_to_video_screen(self):
        self.stacked_widget.setCurrentWidget(self.video_screen)

    def switch_to_main_menu(self):
        self.stacked_widget.setCurrentWidget(self.main_menu)


def main():
    app = QApplication(sys.argv)

    window = BilliardSystemGUI()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
