#!/usr/bin/env python3
"""
Edge AI Attendance - PC Inference Test
Face detection and recognition using InsightFace
"""

import cv2
import numpy as np
import time
import argparse
import os
import sys
import pickle
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

try:
    from insightface.app import FaceAnalysis
except ImportError:
    print("Error: insightface not installed. Run: pip install insightface onnxruntime-gpu")
    sys.exit(1)


class AttendanceSystem:
    def __init__(self, model_name='buffalo_l', db_path=None):
        print("Initializing InsightFace...")
        self.app = FaceAnalysis(name=model_name, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        self.app.prepare(ctx_id=0, det_size=(640, 640))
        print(f"InsightFace initialized with model: {model_name}")

        # Database
        self.db_path = db_path or os.path.join(PROJECT_ROOT, 'database/embeddings.pkl')
        self.database = {}
        self.attendance_log = []

        self._load_database()

    def _load_database(self):
        """Load face database"""
        if os.path.exists(self.db_path):
            with open(self.db_path, 'rb') as f:
                self.database = pickle.load(f)
            print(f"Database loaded: {len(self.database)} faces")
        else:
            print("No existing database found")

    def _save_database(self):
        """Save face database"""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        with open(self.db_path, 'wb') as f:
            pickle.dump(self.database, f)
        print(f"Database saved: {len(self.database)} faces")

    def register_face(self, frame, name):
        """Register a new face"""
        faces = self.app.get(frame)

        if len(faces) == 0:
            print("No face detected")
            return False
        elif len(faces) > 1:
            print("Multiple faces detected, please show only one face")
            return False

        embedding = faces[0].embedding
        self.database[name] = {
            'embedding': embedding,
            'registered_at': datetime.now().isoformat()
        }
        self._save_database()
        print(f"Face registered: {name}")
        return True

    def recognize_face(self, embedding, threshold=0.5):
        """Recognize face by comparing embeddings"""
        if not self.database:
            return None, 0.0

        best_match = None
        best_score = 0.0

        for name, data in self.database.items():
            # Cosine similarity
            similarity = np.dot(embedding, data['embedding']) / \
                        (np.linalg.norm(embedding) * np.linalg.norm(data['embedding']))

            if similarity > best_score:
                best_score = similarity
                best_match = name

        if best_score > threshold:
            return best_match, best_score
        return None, best_score

    def process_frame(self, frame):
        """Process frame for face detection and recognition"""
        faces = self.app.get(frame)

        results = []
        for face in faces:
            bbox = face.bbox.astype(int)
            embedding = face.embedding

            name, score = self.recognize_face(embedding)

            results.append({
                'bbox': bbox.tolist(),
                'name': name,
                'score': score,
                'age': int(face.age) if hasattr(face, 'age') else None,
                'gender': 'M' if hasattr(face, 'gender') and face.gender == 1 else 'F' if hasattr(face, 'gender') else None
            })

        return results

    def mark_attendance(self, name):
        """Mark attendance for a person"""
        timestamp = datetime.now().isoformat()
        self.attendance_log.append({
            'name': name,
            'timestamp': timestamp
        })
        print(f"Attendance marked: {name} at {timestamp}")

    def draw_results(self, frame, results):
        """Draw detection and recognition results"""
        for det in results:
            x1, y1, x2, y2 = det['bbox']

            # Color based on recognition
            if det['name']:
                color = (0, 255, 0)  # Green for recognized
                label = f"{det['name']} ({det['score']:.2f})"
            else:
                color = (0, 165, 255)  # Orange for unknown
                label = f"Unknown ({det['score']:.2f})"

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Draw label
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - 25), (x1 + w, y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Draw age/gender if available
            info_parts = []
            if det['age']:
                info_parts.append(f"Age:{det['age']}")
            if det['gender']:
                info_parts.append(det['gender'])
            if info_parts:
                info = ' '.join(info_parts)
                cv2.putText(frame, info, (x1, y2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Draw database info
        h = frame.shape[0]
        cv2.rectangle(frame, (10, h - 80), (250, h - 10), (0, 0, 0), -1)
        cv2.putText(frame, f"Database: {len(self.database)} faces", (20, h - 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"Attendance: {len(self.attendance_log)}", (20, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # Draw instructions
        cv2.putText(frame, "Press 'r' to register, 'a' to mark attendance",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        return frame

    def save_attendance_log(self, path='attendance_log.json'):
        """Save attendance log to file"""
        import json
        with open(path, 'w') as f:
            json.dump(self.attendance_log, f, indent=2)
        print(f"Attendance log saved to {path}")


def main():
    parser = argparse.ArgumentParser(description='Attendance System Inference Test')
    parser.add_argument('--source', type=str, default='0',
                        help='Video source (0 for webcam, or video file path)')
    parser.add_argument('--model', type=str, default='buffalo_l',
                        help='InsightFace model name')
    parser.add_argument('--database', type=str, default=None,
                        help='Path to face database')
    parser.add_argument('--register', type=str, default=None,
                        help='Name to register (captures single face)')
    parser.add_argument('--save', action='store_true', help='Save output video')
    parser.add_argument('--no-display', action='store_true', help='Disable display')
    args = parser.parse_args()

    attendance = AttendanceSystem(model_name=args.model, db_path=args.database)

    # Open video source
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Cannot open video source {args.source}")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30

    print(f"Video source: {args.source} ({w}x{h} @ {fps_video:.1f} FPS)")

    # Quick registration mode
    if args.register:
        print(f"Registration mode: Press 'c' to capture face for '{args.register}'")

    writer = None
    if args.save:
        output_path = 'output_attendance.mp4'
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps_video, (w, h))
        print(f"Saving output to: {output_path}")

    print("\nStarting inference... Press 'q' to quit")
    print("-" * 50)

    fps_counter = []
    registering = False
    register_name = args.register

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.time()

        # Process frame
        results = attendance.process_frame(frame)
        frame = attendance.draw_results(frame, results)

        # Calculate FPS
        fps = 1.0 / (time.time() - start_time)
        fps_counter.append(fps)
        if len(fps_counter) > 30:
            fps_counter.pop(0)
        avg_fps = sum(fps_counter) / len(fps_counter)

        cv2.putText(frame, f'FPS: {avg_fps:.1f}', (w - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f'Faces: {len(results)}', (w - 120, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if registering:
            cv2.putText(frame, f"Registering: {register_name}", (w//2 - 100, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        if writer:
            writer.write(frame)

        if not args.no_display:
            cv2.imshow('Attendance System Test', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                # Start registration
                registering = True
                register_name = input("Enter name to register: ") if not args.register else args.register
            elif key == ord('c') and registering:
                # Capture for registration
                ret2, capture_frame = cap.read()
                if ret2:
                    if attendance.register_face(capture_frame, register_name):
                        registering = False
            elif key == ord('a'):
                # Mark attendance for recognized faces
                for det in results:
                    if det['name']:
                        attendance.mark_attendance(det['name'])

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # Save attendance log
    if attendance.attendance_log:
        attendance.save_attendance_log()

    print(f"\nTotal faces in database: {len(attendance.database)}")
    print(f"Total attendance records: {len(attendance.attendance_log)}")


if __name__ == '__main__':
    main()
