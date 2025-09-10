from manim import *


class BilliardPipeline(MovingCameraScene):
    def construct(self):
        # --- Step 1: Side view table + camera ---
        # Table body
        table_body = Rectangle(
            width=6, height=0.7, color=DARK_BROWN, fill_color=DARK_BROWN, fill_opacity=1
        )

        # Legs
        leg_left = Rectangle(
            width=0.4,
            height=1.2,
            color=DARK_BROWN,
            fill_color=DARK_BROWN,
            fill_opacity=1,
        )
        leg_left.next_to(table_body, DOWN).shift(LEFT * 2.5)

        leg_right = Rectangle(
            width=0.4,
            height=1.2,
            color=DARK_BROWN,
            fill_color=DARK_BROWN,
            fill_opacity=1,
        )
        leg_right.next_to(table_body, DOWN).shift(RIGHT * 2.5)

        side_table = VGroup(table_body, leg_left, leg_right)

        # Camera above
        camera_symbol = Triangle(color=GRAY).scale(0.5).next_to(table_body, UP * 8)
        camera_label = Text("Camera", font_size=24).next_to(camera_symbol, UP)

        # Show side view
        self.play(FadeIn(side_table), FadeIn(camera_symbol), Write(camera_label))
        self.wait(3)

        # --- Step 2: Transition to overhead view ---
        # Create table cloth that will fade out

        # Rotate the table body to become the overhead frame while fading out other elements
        table_frame_top = Rectangle(
            width=12, height=6, color=DARK_BROWN, fill_color=DARK_BROWN, fill_opacity=1
        )

        self.play(
            Transform(table_body, table_frame_top),
            FadeOut(leg_left),
            FadeOut(leg_right),
            FadeOut(camera_symbol),
            FadeOut(camera_label),
        )

        # Add the blue cloth on top after rotation
        cloth_top = Rectangle(
            width=11, height=5, color=BLUE, fill_color=BLUE, fill_opacity=1
        ).move_to(table_body.get_center())

        # Create billiard balls - scattered layout like in the image
        # White cue ball (bottom right area)
        cue_ball = Circle(
            radius=0.15, color=WHITE, fill_color=WHITE, fill_opacity=1
        ).shift(DOWN * 1.7 + RIGHT * 2.0)

        # Orange ball (lower middle)
        ball_orange = Circle(
            radius=0.15, color=ORANGE, fill_color=ORANGE, fill_opacity=1
        ).shift(DOWN * 0.8 + RIGHT * 0.8)

        # Yellow ball with stripe (top right area)
        ball_yellow = Circle(
            radius=0.15, color=YELLOW, fill_color=YELLOW, fill_opacity=1
        ).shift(UP * 1.8 + RIGHT * 3.0)

        # Black 8-ball (left bottom)
        ball_8 = Circle(
            radius=0.15, color=GRAY_D, fill_color=GRAY_D, fill_opacity=1
        ).shift(DOWN * 0.7 + LEFT * 2.0)

        # Red ball (middle left)
        ball_red = Circle(radius=0.15, color=RED, fill_color=RED, fill_opacity=1).shift(
            LEFT * 2.8
        )

        # Pink/Red ball (middle right)
        ball_pink = Circle(
            radius=0.15, color="#FF69B4", fill_color="#FF69B4", fill_opacity=1
        ).shift(RIGHT * 3.0)

        # Green ball (top left area)
        ball_green = Circle(
            radius=0.15, color=GREEN_D, fill_color=GREEN_D, fill_opacity=1
        ).shift(UP * 1.8 + LEFT * 2.2)

        balls = VGroup(
            cue_ball,
            ball_orange,
            ball_yellow,
            ball_8,
            ball_red,
            ball_pink,
            ball_green,
        )

        self.play(FadeIn(cloth_top), FadeIn(balls, lag_ratio=0.1))
        self.wait(3)

        # --- Step 3: Add red border around table cloth ---
        cloth_border = Rectangle(
            width=11, height=5, color=BLACK, fill_opacity=0, stroke_width=8
        ).move_to(cloth_top.get_center())

        self.play(Create(cloth_border))
        self.wait(1)

        # --- Step 4: Expand cloth to full table size ---
        # Create expanded cloth that matches the table frame size
        expanded_cloth = Rectangle(
            width=12, height=6, color=BLUE, fill_color=BLUE, fill_opacity=1
        ).move_to(table_body.get_center())

        # Create expanded border to match the new cloth size
        expanded_border = Rectangle(
            width=12, height=6, color=RED, fill_opacity=0, stroke_width=4
        ).move_to(table_body.get_center())

        # Make the red border disappear instantly
        self.remove(cloth_border)

        # Then fade out the table frame and expand the cloth
        self.play(
            FadeOut(table_body),  # Make the brown table frame disappear
            Transform(cloth_top, expanded_cloth),  # Expand the cloth to full size
            run_time=2,
        )
        self.wait(1)

        # --- Step 5: Ball Detection Scene ---
        # Draw circles around all balls as final scene
        ball_circles = VGroup()
        yellow_ball_circle = None

        for i, ball in enumerate(balls):
            circle = Circle(
                radius=0.3, color=WHITE, fill_opacity=0, stroke_width=3
            ).move_to(ball.get_center())
            ball_circles.add(circle)

            # Track the yellow ball's circle
            if ball == ball_yellow:
                yellow_ball_circle = circle

        self.play(Create(ball_circles))
        self.wait(2)

        # --- Step 6: Billiard Shot Simulation ---
        # Keep detection circles visible (don't fade them out)

        # Calculate trajectory direction first to align cue stick
        pink_ball_pos = ball_pink.get_center()
        white_ball_pos = cue_ball.get_center()

        # Direction from white to pink
        direction = pink_ball_pos - white_ball_pos
        direction_normalized = direction / np.linalg.norm(direction)

        # Create cue stick aligned with trajectory direction
        cue_stick_start = white_ball_pos - direction_normalized * 1.5
        cue_stick_end = white_ball_pos - direction_normalized * 0.3

        cue_stick = Line(
            start=cue_stick_start,
            end=cue_stick_end,
            color=BLACK,
            stroke_width=8,
        )

        self.play(FadeIn(cue_stick))
        self.wait(1)

        # Animate cue stick hitting the ball (move along the calculated direction)
        self.play(cue_stick.animate.shift(direction_normalized * 0.5), run_time=0.3)

        # Remove cue stick
        self.play(FadeOut(cue_stick), run_time=0.2)

        # Contact point (just before collision)
        contact_distance = 0.3  # Just touching
        contact_point = pink_ball_pos - direction_normalized * contact_distance

        # Pink ball goes to right corner pocket
        corner_pocket = np.array([5.5, 2.5, 0])

        # White ball moves perpendicular to the pink ball's path after collision
        # Pink ball direction (from contact point to corner pocket)
        pink_direction = corner_pocket - contact_point
        pink_direction_normalized = pink_direction / np.linalg.norm(pink_direction)

        # White ball moves perpendicular to pink ball's path
        tangent_direction = np.array(
            [-pink_direction_normalized[1], pink_direction_normalized[0], 0]
        )
        white_ball_final = contact_point + tangent_direction * 2.0

        # Find the circles that correspond to the white and pink balls
        white_ball_circle = None
        pink_ball_circle = None

        for i, ball in enumerate(balls):
            if ball == cue_ball:
                white_ball_circle = ball_circles[i]
            elif ball == ball_pink:
                pink_ball_circle = ball_circles[i]

        # Create trajectory lines (thicker)
        # White ball trajectory: start -> contact point -> final position
        white_trajectory_1 = Line(
            start=white_ball_pos, end=contact_point, color=RED, stroke_width=6
        )
        white_trajectory_2 = Line(
            start=contact_point, end=white_ball_final, color=RED, stroke_width=6
        )

        # Pink ball trajectory: contact point -> corner pocket
        pink_trajectory = Line(
            start=contact_point
            + direction_normalized * 0.3,  # Start from pink ball position at contact
            end=corner_pocket,
            color=RED,
            stroke_width=6,
        )

        # Animate white ball moving to contact point with trajectory appearing simultaneously
        self.play(
            cue_ball.animate.move_to(contact_point),
            white_ball_circle.animate.move_to(contact_point),
            Create(white_trajectory_1),
            run_time=1.0,
        )

        # Simultaneous collision effects with trajectories appearing as balls move
        self.play(
            cue_ball.animate.move_to(white_ball_final),  # White ball tangent movement
            white_ball_circle.animate.move_to(white_ball_final),  # White circle follows
            Create(white_trajectory_2),  # White ball post-collision trajectory
            ball_pink.animate.move_to(corner_pocket),  # Pink ball to corner
            pink_ball_circle.animate.move_to(corner_pocket),  # Pink circle follows
            Create(pink_trajectory),  # Pink ball trajectory
            run_time=1.5,
            rate_func=rate_functions.ease_out_quad,
        )

        # --- Step 7: Position Area Annotation ---
        # Create a big circle around the white ball's final position
        position_area_circle = Circle(
            radius=0.8, color=PURPLE, fill_opacity=0, stroke_width=4
        ).move_to(white_ball_final)

        # Add annotation text
        position_text = Text("Position Area", font_size=24, color=PURPLE)
        # Position the text centered above the circle
        position_text.next_to(position_area_circle, UP, buff=0.1)

        # Add "NEXT" text above the yellow ball
        next_text = Text("NEXT", font_size=20, color=YELLOW, weight=BOLD)
        next_text.next_to(yellow_ball_circle, UP, buff=0.1)

        # Show the position area annotation and mark next ball simultaneously
        self.play(
            Create(position_area_circle),
            Write(position_text),
            yellow_ball_circle.animate.set_color(YELLOW).set_stroke(width=5),
            Write(next_text),
        )

        self.wait(2)
