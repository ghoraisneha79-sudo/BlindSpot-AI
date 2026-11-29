import type {Metadata} from 'next';
import './globals.css';
export const metadata:Metadata={title:'BlindSpot AI | Reliability Studio',description:'Uncertainty-aware computer vision research workbench'};
export default function RootLayout({children}:{children:React.ReactNode}){return <html lang="en"><body>{children}</body></html>}
