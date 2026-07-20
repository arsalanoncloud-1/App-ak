// MediaPipe landmark connections for skeleton drawing

export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],           // Thumb
  [0, 5], [5, 6], [6, 7], [7, 8],           // Index
  [5, 9], [9, 10], [10, 11], [11, 12],      // Middle
  [9, 13], [13, 14], [14, 15], [15, 16],    // Ring
  [13, 17], [17, 18], [18, 19], [19, 20],   // Pinky
  [0, 17],                                   // Palm
];

export const POSE_CONNECTIONS = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],  // Arms
  [11, 23], [12, 24], [23, 24],                       // Torso
  [0, 1], [1, 2], [2, 3], [3, 7],                     // Face left
  [0, 4], [4, 5], [5, 6], [6, 8],                     // Face right
  [9, 10],                                             // Mouth
];

export function drawSkeleton(ctx, structuredLandmarks, width, height) {
  if (!structuredLandmarks) return;

  ctx.clearRect(0, 0, width, height);

  // Draw pose connections
  if (structuredLandmarks.pose && structuredLandmarks.pose.length > 0) {
    ctx.strokeStyle = 'rgba(0, 122, 255, 0.8)';
    ctx.lineWidth = 3;
    POSE_CONNECTIONS.forEach(([a, b]) => {
      const pa = structuredLandmarks.pose[a];
      const pb = structuredLandmarks.pose[b];
      if (pa && pb && (pa.visibility ?? 1) > 0.5 && (pb.visibility ?? 1) > 0.5) {
        ctx.beginPath();
        ctx.moveTo(pa.x * width, pa.y * height);
        ctx.lineTo(pb.x * width, pb.y * height);
        ctx.stroke();
      }
    });

    ctx.fillStyle = '#007AFF';
    structuredLandmarks.pose.forEach((p) => {
      if ((p.visibility ?? 1) > 0.5) {
        ctx.beginPath();
        ctx.arc(p.x * width, p.y * height, 4, 0, Math.PI * 2);
        ctx.fill();
      }
    });
  }

  drawHand(ctx, structuredLandmarks.left_hand, width, height, '#22C55E');
  drawHand(ctx, structuredLandmarks.right_hand, width, height, '#F59E0B');
}

function drawHand(ctx, hand, width, height, color) {
  if (!hand || hand.length === 0) return;

  ctx.strokeStyle = color;
  ctx.lineWidth = 2.5;
  HAND_CONNECTIONS.forEach(([a, b]) => {
    const pa = hand[a];
    const pb = hand[b];
    if (pa && pb) {
      ctx.beginPath();
      ctx.moveTo(pa.x * width, pa.y * height);
      ctx.lineTo(pb.x * width, pb.y * height);
      ctx.stroke();
    }
  });

  ctx.fillStyle = color;
  hand.forEach((p) => {
    ctx.beginPath();
    ctx.arc(p.x * width, p.y * height, 3, 0, Math.PI * 2);
    ctx.fill();
  });
}
